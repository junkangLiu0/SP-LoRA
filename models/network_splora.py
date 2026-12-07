import torch
import torch.nn as nn
from torch.nn import functional as F
try:
    from timm.models.layers.weight_init import trunc_normal_
except ModuleNotFoundError:
    # timm >= 1.0 moved weight initialization helpers to timm.layers.
    from timm.layers import trunc_normal_
import copy
import math
import logging

from models.vit import VisionTransformer, PatchEmbed, resolve_pretrained_cfg, build_model_with_cfg, checkpoint_filter_fn
from models.decomposed_splora import Attention_LoRA
# from models.decomposed_lora_kv import Attention_LoRA


class ViT(VisionTransformer):
    def __init__(
            self, img_size=224, patch_size=16, in_chans=3, num_classes=1000, global_pool='token',
            embed_dim=768, depth=12, num_heads=12, mlp_ratio=4., qkv_bias=True, representation_size=None,
            drop_rate=0., attn_drop_rate=0., drop_path_rate=0., weight_init='', init_values=None,
            embed_layer=PatchEmbed, norm_layer=None, act_layer=None, attn_fn=Attention_LoRA, n_tasks=10, rank=64):

        super().__init__(img_size=img_size, patch_size=patch_size, in_chans=in_chans, num_classes=num_classes, global_pool=global_pool,
            embed_dim=embed_dim, depth=depth, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, representation_size=representation_size,
            drop_rate=drop_rate, attn_drop_rate=attn_drop_rate, drop_path_rate=drop_path_rate, weight_init=weight_init, init_values=init_values,
            embed_layer=embed_layer, norm_layer=norm_layer, act_layer=act_layer, attn_fn=attn_fn, n_tasks=n_tasks, rank=rank)

    def embed_tokens(self, x):
        """Residual token sequence after CLS/position embedding, before block 0."""
        x = self.patch_embed(x)
        x = torch.cat((self.cls_token.expand(x.shape[0], -1, -1), x), dim=1)

        x = x + self.pos_embed[:,:x.size(1),:]
        x = self.pos_drop(x)
        return x

    def forward_tokens(self, x, task_id, register_blk=-1, get_feat=False, get_cur_feat=False):
        """Encode saved tokens without repeating patch or position embedding."""
        for i,blk in enumerate(self.blocks):
            x = blk(x, task_id, register_blk==i, get_feat=get_feat, get_cur_feat=get_cur_feat)

        x = self.norm(x)
        
        return x

    def forward(self, x, task_id, register_blk=-1, get_feat=False, get_cur_feat=False):
        return self.forward_tokens(self.embed_tokens(x), task_id, register_blk,
                                   get_feat, get_cur_feat)



def _create_vision_transformer(variant, pretrained=False, **kwargs):
    if kwargs.get('features_only', None):
        raise RuntimeError('features_only not implemented for Vision Transformer models.')

    # NOTE this extra code to support handling of repr size for in21k pretrained models
    # pretrained_cfg = resolve_pretrained_cfg(variant, kwargs=kwargs)
    pretrained_cfg = resolve_pretrained_cfg(variant)
    # timm 1.x returns a PretrainedCfg dataclass instead of a mapping.
    default_num_classes = (pretrained_cfg['num_classes']
                           if isinstance(pretrained_cfg, dict)
                           else pretrained_cfg.num_classes)
    num_classes = kwargs.get('num_classes', default_num_classes)
    repr_size = kwargs.pop('representation_size', None)
    if repr_size is not None and num_classes != default_num_classes:
        repr_size = None

    model = build_model_with_cfg(
        ViT, variant, pretrained,
        pretrained_cfg=pretrained_cfg,
        representation_size=repr_size,
        pretrained_filter_fn=checkpoint_filter_fn,
        pretrained_custom_load='npz' in (
            pretrained_cfg.get('url', '') if isinstance(pretrained_cfg, dict)
            else (pretrained_cfg.url or '')),
        **kwargs)
    return model


class MANet(nn.Module):

    def __init__(self, args, attention_cls=Attention_LoRA):
        super(MANet, self).__init__()

        model_kwargs = dict(patch_size=16, 
                            img_size=args.get('img_size', 224),
                            embed_dim=args.get('embd_dim', 768),
                            depth=args.get('depth', 12),
                            num_heads=args.get('num_heads', 12),
                            n_tasks=args["total_sessions"], 
                            rank=args["rank"],
                            attn_fn=attention_cls,
                            )
        pretrained_path = args.get('pretrained_path') if args.get('pretrained', True) else None
        self.image_encoder = _create_vision_transformer(
            'vit_base_patch16_224_in21k',
            pretrained=args.get('pretrained', True) and not pretrained_path, **model_kwargs)
        if pretrained_path:
            state = torch.load(pretrained_path, map_location='cpu', weights_only=True)
            state = state.get('state_dict', state)
            incompatible = self.image_encoder.load_state_dict(state, strict=False)
            allowed = {'cls_token_grow', 'pos_embed_grow'}
            # These MoE2LoRA statistics are initialized locally and have no
            # counterpart in the pretrained backbone checkpoint.
            adapter_statistics = (
                '.attn.gradient_history', '.attn.gradient_history_tasks',
                '.attn.gradient_history_phase', '.attn.shared_output_sensitivity',
            )
            missing = [key for key in incompatible.missing_keys
                       if key not in allowed and '.S_lora.' not in key and '.P_lora.' not in key
                       and not key.endswith(adapter_statistics)]
            if missing or incompatible.unexpected_keys:
                raise RuntimeError(f'Incompatible pretrained checkpoint: missing={missing}, '
                                   f'unexpected={incompatible.unexpected_keys}')
            logging.info('Loaded local pretrained ViT weights: %s', pretrained_path)
        # self.image_encoder =_create_vision_transformer("vit_base_patch16_224.dino", 
        #                     pretrained=True, **model_kwargs)


        self.class_num = args["init_cls"]
        self.dim = args["embd_dim"]
        self.use_visual_prototypes = str(args.get('use_visual_prototypes', False)).lower() in ('true', '1', 'yes', 'y', 't')
        self.prototype_alpha = float(args.get('prototype_alpha', 0.2))
        if not math.isfinite(self.prototype_alpha) or not 0 <= self.prototype_alpha <= 1:
            raise ValueError('prototype_alpha must be finite and in [0, 1]')
        self.register_buffer('visual_prototypes', torch.empty(0, self.dim))
        head_sizes = args.get('task_sizes') or [self.class_num] * args['total_sessions']
        self.classifier_pool = nn.ModuleList([
            nn.Linear(args['embd_dim'], size, bias=False) for size in head_sizes
        ])

        for m in self.classifier_pool.modules():
            if isinstance(m, nn.Linear):
                trunc_normal_(m.weight, std=.02)
                
        self.numtask = 0
        self.use_RP=False
        self.W_rand = None
        self.weight = None

    @property
    def feature_dim(self):
        return self.image_encoder.out_dim

    def extract_vector(self, image,  task_id=None):
        if task_id is None:
            task_id = self.numtask-1

        image_features = self.image_encoder(image, task_id)
        image_features = image_features[:,0,:]
        return image_features

    def forward(self, image, get_feat=False, get_cur_feat=False, fc_only=False):

        if (not self.use_RP) or self.classifier_pool[self.numtask-1].weight.requires_grad:
            if fc_only:
                fc_outs = []
                
                for ti in range(self.numtask):
                    fc_outs.append(1*(F.linear(F.normalize(image, p=2, dim=1),F.normalize(self.classifier_pool[ti].weight, p=2, dim=1))))

                return torch.cat(fc_outs, dim=1)

            # logits = []
            image_features = self.image_encoder(image, task_id=self.numtask-1, get_feat=get_feat, get_cur_feat=get_cur_feat)
            class_tokens = image_features[:,0,:]
            class_tokens = class_tokens.view(class_tokens.size(0),-1)
            
            patch_tokens = image_features[:,1:,:]

            logits = 1*(F.linear(F.normalize(class_tokens, p=2, dim=1),F.normalize(self.classifier_pool[self.numtask-1].weight, p=2, dim=1)))

            return {
                'logits': logits,
                'features': class_tokens,
                'patch_tokens': patch_tokens
            }
        
        else:
            image_features = self.image_encoder(image, task_id=self.numtask-1, get_feat=get_feat, get_cur_feat=get_cur_feat)
            class_tokens = image_features[:,0,:]
            # class_tokens = F.normalize(class_tokens, dim=1, p=2)
            class_tokens = class_tokens.view(class_tokens.size(0),-1)
            
            patch_tokens = image_features[:,1:,:]

            if self.W_rand is not None:
                inn = torch.nn.functional.relu(class_tokens @ self.W_rand)
            else:
                inn = class_tokens

            assert self.weight is not None
            logits = F.linear(inn,self.weight)
            return {
                'logits': logits,
                'features': class_tokens,
                'patch_tokens': patch_tokens
            }
    
    def get_logits_per_task(self, image_features, with_grad:bool=True):
        
        weights, logits = [], []
        for head in self.classifier_pool[:self.numtask]:
            if with_grad:
                logits.append(1*(F.linear(F.normalize(image_features, p=2, dim=1),
                                        F.normalize(head.weight, p=2, dim=1))))
            else:
                logits.append(1*(F.linear(F.normalize(image_features, p=2, dim=1),
                                        F.normalize(head.weight, p=2, dim=1).detach())))
            weights.append(F.normalize(head.weight, p=2, dim=1))
            
        return torch.stack(logits).permute(1,0,2)


    def interface(self, image, task_id = None):
        image_features = self.image_encoder(image, task_id=self.numtask-1 if task_id is None else task_id)
        image_features = image_features[:,0,:]
        image_features = image_features.view(image_features.size(0),-1)

        logits = []

        for head in self.classifier_pool[:self.numtask]:
            logits.append(1*(F.linear(F.normalize(image_features, p=2, dim=1),F.normalize(head.weight, p=2, dim=1))))

        logits = torch.cat(logits,1)
        # New classes have no prototypes during training. Fuse only once the
        # post-merge bank covers all seen classifier heads, as in KPLoRA.
        if self.use_visual_prototypes and self.visual_prototypes.shape[0] == logits.shape[1]:
            prototype_logits = F.linear(F.normalize(image_features, p=2, dim=1),
                                        F.normalize(self.visual_prototypes, p=2, dim=1))
            logits = (1 - self.prototype_alpha) * logits + self.prototype_alpha * prototype_logits
        return logits
 
    def update_fc(self, nb_classes):
        self.numtask += 1

    def copy(self):
        return copy.deepcopy(self)

    def freeze(self):
        for param in self.parameters():
            param.requires_grad = False
        self.eval()

        return self
