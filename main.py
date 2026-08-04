import cv2
from OSNet_Extractor import OSNetFeatureExtractor
import os
import faiss
import numpy as np
from model import RetinaNetDetector
import torch
from KalmanFilter import KalmanFilter
import os
import time


class Main:

    def __init__(self):
        self.extractor = OSNetFeatureExtractor(
            model_name="osnet_x1_0",
            checkpoint_path=os.environ.get('EXTRACTOR_PATH'),
            pretrained=False)
        self.extracted_dim=os.environ.get('EXTRACTED_DIM')
        self.baseIndex=faiss.IndexFlatIP(int(self.extracted_dim))
        self.Index=faiss.IndexIDMap(self.baseIndex)
        self.detection_threshold=float(os.environ.get('THRESHOLD'))
        self.similarity_threshold=float(os.environ.get('SIMILARITY_THRESHOLD'))
        self.model=RetinaNetDetector(threshold=self.detection_threshold)
        self.cap=cv2.VideoCapture(0)
        self.kf=None
        self.current_id=0
        self.status_vector=np.zeros((8,1))
        self.color_green=(0,255,0)

    def get_frame(self):
        ret,frame=self.cap.read()
        if ret is None:
            return None
        else:
            return frame
        
    def transform_frame(self,frame):
        return torch.from_numpy(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)).permute(2, 0, 1).to(device=self.model.device)
    
    def make_pred(self,transformed_frame):
        predictions,(inf_time,fps)= self.model(transformed_frame)
        
        if len(predictions) != 0:
            for box,_,score in zip(predictions['boxes'],predictions['labels'],predictions['scores']):
                x1,y1,x2,y2=box.tolist()
                x1 = int(x1)
                y1 = int(y1)
                x2 = int(x2)
                y2 = int(y2)
                if score>self.detection_threshold:
                    return ([x1,y1,x2,y2],score)
        else:
            return None
    
    def draw_rect(self,frame,coordinates,color=(0,0,255)):
        cv2.rectangle(frame,(coordinates[0], coordinates[1]),(coordinates[2], coordinates[3]),color,2)

    def crop_image(self,frame,coordinates):
        return frame[coordinates[1]:coordinates[3],coordinates[0]:coordinates[2]]

    def similarity_search(self,cropped_image):
        if self.Index.ntotal==0:
            self.Index.add_with_ids(cropped_image,np.expand_dims(np.array(self.current_id).astype('int64'),axis=0))
            assigned_id=self.current_id
            self.current_id +=1
            return assigned_id

        else:
            D,I=self.Index.search(cropped_image,1)
            print(f"Eslesme Skoru: {D[0][0]:.3f} | Hedef ID: {I[0][0]}")
            if D[0][0]<self.similarity_threshold:
                self.Index.add_with_ids(cropped_image,np.expand_dims(np.array(self.current_id).astype('int64'),axis=0))
                assigned_id=self.current_id
                self.current_id +=1
                return assigned_id
            else:
                return I[0][0]
    
    def show_processed_frame(self,frame):
        cv2.imshow('Frame',frame)
    
    def KalmanFilter(self,measurement_vector=None,elapsed_time=1):
        if self.kf is None :
            self.kf=KalmanFilter(self.status_vector,measurement_vector if measurement_vector is not None else np.zeros((4,1)))
            return self.kf(measurement_vector,elapsed_time)
        else:
            return self.kf(measurement_vector,elapsed_time=elapsed_time)
    
    def calculate_time(self,t1):
        t2=time.time()
        return t2-t1
    
    def feature_extractor(self,cropped_image):
        return  np.expand_dims(self.extractor.extract(cropped_image,'BGR'),axis=0).astype('float32')



    def put_text(self,frame,coordinates,text):
        cv2.putText(frame,text,(coordinates[0], coordinates[1] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,0.5,(0, 0, 255),
            2,cv2.LINE_AA)

    def Test(self):
        number_of_none_frames=0
        coordinates=None
        score=None
        while True:
            coordinates=None
            score=None
            frame=self.get_frame()
            pred_frame=self.transform_frame(frame)
            coordinates_and_score=self.make_pred(pred_frame)
            if coordinates_and_score is None :
                if  number_of_none_frames<3:
                    (cx,cy,w,h)=self.KalmanFilter().flatten()[:4]
                    kx1=int(cx-(w/2))
                    ky1=int(cy-(h/2))
                    kx2=int(cx+(w/2))
                    ky2=int(cy+(h/2))
                    coordinates=(kx1,ky1,kx2,ky2)
                    self.draw_rect(frame,coordinates,color=self.color_green)
                    number_of_none_frames+=1
            else:
                number_of_none_frames=0
                (coordinates,score)=coordinates_and_score
                (x1,y1,x2,y2)=coordinates
                x1 = int(x1)
                y1 = int(y1)
                x2 = int(x2)
                y2 = int(y2)
                cx=int((x1+x2)/2)
                cy=int((y1+y2)/2)
                w=int(x2-x1)
                h=int(y2-y1)
                self.KalmanFilter(np.array((cx,cy,w,h),dtype=np.float32))
                self.draw_rect(frame,coordinates)

                
            if coordinates is not None: 
                cropped_image=self.crop_image(frame,coordinates)
                if cropped_image.size != 0:
                    feature_embedding=self.feature_extractor(cropped_image)
                    matched_id=self.similarity_search(feature_embedding)
                    text=f'id:{matched_id},score:{0 if score is  None else score:.2f}'
                    self.put_text(frame,coordinates,text)

            self.show_processed_frame(frame)
            if cv2.waitKey(1) &0xFF==ord('q'):
                break
        
        cv2.destroyAllWindows()
        self.cap.release()

    def __call__(self):
        return self.Test()

if __name__ =='__main__':
    Main=Main()
    Main()



