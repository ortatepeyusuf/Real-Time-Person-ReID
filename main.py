import cv2
from OSNet_Extractor import OSNetFeatureExtractor
import os
import faiss
import numpy as np
from model import RetinaNetDetector
import torch

class Test:
    def __init__(self, extractor_path,threshold):
        self.extractor = OSNetFeatureExtractor(
            model_name="osnet_x1_0",
            checkpoint_path=extractor_path,
            pretrained=False)
        self.extracted_dim=512
        self.baseIndex=faiss.IndexFlatIP(self.extracted_dim)
        self.Index=faiss.IndexIDMap(self.baseIndex)
        self.detection_threshold=threshold
        self.similarity_threshold=0.7
        self.model = RetinaNetDetector(threshold=self.detection_threshold)
        

    def main(self):
        cap = cv2.VideoCapture(0)
        id = 0
        text=''

        while True:
            ret, frame = cap.read()
            pred_frame=torch.from_numpy(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)).permute(2, 0, 1).to(device=self.model.device)
            predictions,(inf_time,fps) = self.model(pred_frame)
            t2=f"Model Inference Time:{inf_time}"
            t1=f"FPS:{fps}"

            if len(predictions) != 0:
                for box,_,score in zip(predictions['boxes'],predictions['labels'],predictions['scores']):
                    x1,y1,x2,y2=box.tolist()
                    x1 = int(x1)
                    y1 = int(y1)
                    x2 = int(x2)
                    y2 = int(y2)
                    if score>self.detection_threshold:
                        cv2.rectangle(frame,(x1, y1),(x2, y2),(0, 0, 255),2)
                        cropped_image = frame[y1:y2, x1:x2]
                        cropped_feature=np.expand_dims(self.extractor.extract(cropped_image,'BGR'),axis=0).astype('float32')
                        if self.Index.ntotal==0:
                            self.Index.add_with_ids(cropped_feature,np.expand_dims(np.array(id).astype('int64'),axis=0))
                            text=f'id{id}, score:{score:.2f}'
                            cv2.putText(frame,text,(x1, y1 - 10),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0, 0, 255),2,cv2.LINE_AA)
                            cv2.putText(frame,t1,(10,10),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0, 0, 0),2,cv2.LINE_AA)
                            cv2.putText(frame,t2,(10,35),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0, 0, 0),2,cv2.LINE_AA)
                            id=id+1

                        else:
                            D,I=self.Index.search(cropped_feature,1)
                            if D[0][0]<self.similarity_threshold:
                                self.Index.add_with_ids(cropped_feature.astype('float32'),np.expand_dims(np.array(id).astype('int64'),axis=0))
                                text=f'id{id}, score:{score:.2f}'
                                cv2.putText(frame,text,(x1, y1 - 10),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0, 0, 255),2,cv2.LINE_AA)
                                cv2.putText(frame,t1,(10,10),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0, 0, 0),2,cv2.LINE_AA)
                                cv2.putText(frame,t2,(10,35),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0, 0, 0),2,cv2.LINE_AA)
                                id=id+1

                            else:
                                text=f'id{I[0][0]}, score:{score:.2f}'
                                cv2.putText(frame,text,(x1, y1 - 10),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0, 0, 255),2,cv2.LINE_AA)
                                cv2.putText(frame,t1,(10,10),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0, 0, 0),2,cv2.LINE_AA)
                                cv2.putText(frame,t2,(10,35),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0, 0, 0),2,cv2.LINE_AA)
            
            cv2.imshow("Frame", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        cv2.destroyAllWindows()
        cap.release()


if __name__ == "__main__":
    test = Test("models/osnet_x1_0_imagenet.pth",0.5)
    print(test.model.model.head.classification_head.cls_logits.weight.shape)
    test.main()