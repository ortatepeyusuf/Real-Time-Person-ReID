import torch
from torchvision.models.detection import RetinaNet_ResNet50_FPN_Weights,retinanet_resnet50_fpn
import time
import numpy as np


class RetinaNetDetector():
    def __init__(self,threshold):
        self.device='cuda' if torch.cuda.is_available() else 'cpu'
        self.weights=None
        self.model=None
        self.preproc=None
        self.threshold=threshold
        self.build_model()
        
    def build_model(self):
        self.weights=RetinaNet_ResNet50_FPN_Weights.DEFAULT
        self.model=retinanet_resnet50_fpn(weights=  self.weights).to(self.device).eval()
        self.preproc=self.weights.transforms()
    
    def input_transform(self,input) ->torch.Tensor:
        if  isinstance(input,np.ndarray):
            return torch.from_numpy(input)
        elif isinstance(input,torch.Tensor):
            return input
        else:
            raise TypeError(f"Input image must be a NumPy array or torch.Tensor but received{type(input)}")
    
    def calculate_fps_and_inference_time(self,start_time,end_time):
        inf_time=end_time-start_time
        fps=1/inf_time
        return inf_time,fps
    
    def predict(self,input):
        batch=[self.preproc(input)]
        with torch.inference_mode():
            start_time=time.time()
            result= self.model(batch)[0]
            inf_time,fps=self.calculate_fps_and_inference_time(start_time=start_time,end_time=time.time())
            return self.check_threshold(result),(inf_time,fps)
        
    def get_model_info(self):
        model_name=self.model._get_name()
        model_backbone=self.model.backbone
        model_parameters=sum(parameter.numel() for parameter in self.model.parameters())
        info_text=f"Model Name:{model_name}\nModel Backbone:{model_backbone}\nNumber Of Parameters:{model_parameters}"
        return info_text
    
    def check_threshold(self,predictions):
        mask=predictions['scores']>self.threshold
        return {
            "boxes":predictions['boxes'][mask]
            ,"labels":predictions['labels'][mask]
            ,"scores":predictions['scores'][mask]
        }

    def main(self,input):
        input=self.input_transform(input)
        return self.predict(input)
        
    def __call__(self,input):
        return self.main(input)




    
    

