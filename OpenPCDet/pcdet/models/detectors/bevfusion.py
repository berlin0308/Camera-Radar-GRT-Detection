from .detector3d_template import Detector3DTemplate
from .. import backbones_image, view_transforms
from ..backbones_image import img_neck
from ..backbones_2d import fuser


class BevFusion(Detector3DTemplate):
    def __init__(self, model_cfg, num_class, dataset):
        super().__init__(model_cfg=model_cfg, num_class=num_class, dataset=dataset)
        self.module_topology = [
            'vfe', 'backbone_3d', 'map_to_bev_module', 'pfe',
            'image_backbone', 'neck', 'vtransform', 'fuser',
            'backbone_2d', 'dense_head', 'point_head', 'roi_head'
        ]
        self.module_list = self.build_networks()
        align_cfg = self.model_cfg.get('BEV_SPATIAL_ALIGN', None)
        self.bev_align_enabled_cfg = bool(align_cfg and align_cfg.get('ENABLED', False))
        self.bev_align_lambda_default = float(align_cfg.get('LAMBDA', 0.1)) if align_cfg else 0.0
        self.bev_align_projector = None
        if self.bev_align_enabled_cfg:
            from ..bev_align.spatial_bev_align import SpatialBEVAlignProjector

            proj_dim = int(align_cfg.get('PROJ_DIM', 128))
            self.bev_align_projector = SpatialBEVAlignProjector(
                in_channels=self.backbone_2d.num_bev_features,
                proj_dim=proj_dim,
            )
       
    def build_neck(self,model_info_dict):
        if self.model_cfg.get('NECK', None) is None:
            return None, model_info_dict
        neck_module = img_neck.__all__[self.model_cfg.NECK.NAME](
            model_cfg=self.model_cfg.NECK
        )
        model_info_dict['module_list'].append(neck_module)

        return neck_module, model_info_dict
    
    def build_vtransform(self,model_info_dict):
        if self.model_cfg.get('VTRANSFORM', None) is None:
            return None, model_info_dict
        
        vtransform_module = view_transforms.__all__[self.model_cfg.VTRANSFORM.NAME](
            model_cfg=self.model_cfg.VTRANSFORM
        )
        model_info_dict['module_list'].append(vtransform_module)

        return vtransform_module, model_info_dict

    def build_image_backbone(self, model_info_dict):
        if self.model_cfg.get('IMAGE_BACKBONE', None) is None:
            return None, model_info_dict
        image_backbone_module = backbones_image.__all__[self.model_cfg.IMAGE_BACKBONE.NAME](
            model_cfg=self.model_cfg.IMAGE_BACKBONE
        )
        image_backbone_module.init_weights()
        model_info_dict['module_list'].append(image_backbone_module)

        return image_backbone_module, model_info_dict
    
    def build_fuser(self, model_info_dict):
        if self.model_cfg.get('FUSER', None) is None:
            return None, model_info_dict
    
        fuser_module = fuser.__all__[self.model_cfg.FUSER.NAME](
            model_cfg=self.model_cfg.FUSER
        )
        model_info_dict['module_list'].append(fuser_module)
        model_info_dict['num_bev_features'] = self.model_cfg.FUSER.OUT_CHANNEL
        return fuser_module, model_info_dict

    def _forward_until_before_dense_head(self, batch_dict):
        bd = batch_dict
        for mod_name, cur_module in zip(self.module_topology, self.module_list):
            if cur_module is None:
                continue
            if mod_name == 'dense_head':
                break
            bd = cur_module(bd)
        return bd

    @staticmethod
    def _build_bev_align_second_view_batch(batch_dict):
        out = {}
        if 'batch_size' in batch_dict:
            out['batch_size'] = batch_dict['batch_size']
        for k, v in batch_dict.items():
            if k.startswith('bev_align_') and k != 'bev_align_has_view2':
                out[k[len('bev_align_'):]] = v
        for k in ('metadata', 'frame_id', 'use_lead_xyz', 'domain'):
            if k in batch_dict and k not in out:
                out[k] = batch_dict[k]
        return out

    def forward(self, batch_dict):
        align_cfg = self.model_cfg.get('BEV_SPATIAL_ALIGN', None)
        use_bev_align = (
            self.training
            and align_cfg is not None
            and align_cfg.get('ENABLED', False)
            and bool(batch_dict.get('bev_align_has_view2', False))
            and batch_dict.get('domain') == 'cosmos'
            and self.bev_align_projector is not None
        )

        stash_feat = None
        for mod_name, cur_module in zip(self.module_topology, self.module_list):
            if cur_module is None:
                continue
            if use_bev_align and mod_name == 'dense_head':
                stash_feat = batch_dict['spatial_features_2d']
            batch_dict = cur_module(batch_dict)

        if self.training:
            loss, tb_dict, disp_dict = self.get_training_loss(batch_dict)
            if use_bev_align and stash_feat is not None:
                bd2 = self._build_bev_align_second_view_batch(batch_dict)
                bd2 = self._forward_until_before_dense_head(bd2)
                feat2 = bd2['spatial_features_2d']
                z1 = self.bev_align_projector(stash_feat)
                z2 = self.bev_align_projector(feat2)
                from ..bev_align.spatial_bev_align import bev_align_cosine_loss, bev_align_infonce_loss

                loss_type = str(align_cfg.get('LOSS_TYPE', 'infonce')).lower()
                if loss_type == 'infonce':
                    temp = float(align_cfg.get('TEMPERATURE', 0.1))
                    la, pos_sim, neg_sim = bev_align_infonce_loss(z1, z2, temperature=temp)
                    tb_dict['bev_align_pos_sim'] = float(pos_sim.detach().cpu())
                    tb_dict['bev_align_neg_sim'] = float(neg_sim.detach().cpu())
                else:
                    la = bev_align_cosine_loss(z1, z2)
                lam = float(align_cfg.get('LAMBDA', self.bev_align_lambda_default))
                loss = loss + lam * la
                tb_dict['loss_bev_align'] = float(la.detach().cpu())
                tb_dict['loss_bev_align_weighted'] = float((lam * la).detach().cpu())
                tb_dict['loss_total'] = float(loss.detach().cpu())

            ret_dict = {
                'loss': loss
            }
            return ret_dict, tb_dict, disp_dict
        else:
            pred_dicts, recall_dicts = self.post_processing(batch_dict)
            return pred_dicts, recall_dicts

    def get_training_loss(self, batch_dict):
        disp_dict = {}

        loss_trans, tb_dict = batch_dict['loss'], batch_dict['tb_dict']
        tb_dict = {
            **tb_dict,
            'loss_trans': loss_trans.item(),
        }

        loss = loss_trans
        return loss, tb_dict, disp_dict

    def post_processing(self, batch_dict):
        post_process_cfg = self.model_cfg.POST_PROCESSING
        batch_size = batch_dict['batch_size']
        final_pred_dict = batch_dict['final_box_dicts']
        recall_dict = {}
        for index in range(batch_size):
            pred_boxes = final_pred_dict[index]['pred_boxes']

            recall_dict = self.generate_recall_record(
                box_preds=pred_boxes,
                recall_dict=recall_dict, batch_index=index, data_dict=batch_dict,
                thresh_list=post_process_cfg.RECALL_THRESH_LIST
            )

        return final_pred_dict, recall_dict
