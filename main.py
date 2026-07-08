import cv2
from OSNet_Extractor import OSNetFeatureExtractor
from ultralytics import YOLO
import os
import faiss
import numpy as np


class Test:
    def __init__(self, extractor_path):
        self.extractor = OSNetFeatureExtractor(
            model_name="osnet_x1_0",
            checkpoint_path=extractor_path,
            pretrained=False)

        self.model = YOLO("models/yolov8n.pt")
        self.cap = cv2.VideoCapture(0)
        self.extracted_feature_dim=512
        self.quantizer=faiss.IndexFlatL2(self.extracted_feature_dim)
        self.IndexIVFPQ=faiss.IndexIVFPQ(self.quantizer,self.extracted_feature_dim,100,16,8)
        self.IndexIVFPQ.nprobe=10

    
    def calibration(self):
        calibration_data_set=[]
        similarity_threshold=0.15
        print('calibration_started')
        while True:
            ret,frame=self.cap.read()
            if not ret:
                continue

            pred=self.model.predict(frame)[0]
            if len(pred.boxes.data.tolist()):
                for box in pred.boxes.data.tolist():
                    x1,y1,x2,y2,_,_=box
                    cropped_image=frame[int(y1):int(y2),int(x1):int(x2)]
                    cropped_image_features=self.extractor.extract(cropped_image,'BGR')
                    is_similar=False

                    if len(calibration_data_set)>0:
                        for saved_feature in calibration_data_set:
                            distance=np.linalg.norm(cropped_image_features-saved_feature)
                            if distance<similarity_threshold:
                                is_similar=True
                                continue
                    if not is_similar:
                        calibration_data_set.append(cropped_image_features)

            cv2.imshow('Calibration, press q for quit.',frame)
            if cv2.waitKey(1) and len(calibration_data_set)==256:
                print('calibration end..')
                break
        cv2.destroyAllWindows()
        if not (self.IndexIVFPQ.is_trained):
            self.IndexIVFPQ.train(np.array(calibration_data_set))
        self.IndexIVFPQ.add(np.array(calibration_data_set))

    

    def main(self):
        self.calibration()
        #id = 0
        threshold = 0.5

        while True:
            ret, frame = self.cap.read()
            if not ret:
                continue
            

            result = self.model.predict(frame)[0]
            boxes = result.boxes.data.tolist()
            best_score=float('inf')
            best_id=None

            if len(boxes) != 0:
                for box in boxes:
                    x1, y1, x2, y2, conf, _ = box

                    x1 = int(x1)
                    y1 = int(y1)
                    x2 = int(x2)
                    y2 = int(y2)
                    box_width=x2-x1
                    box_height=y2-y1
                    if box_width<50 or box_height<50:
                        continue



                    cropped_image = frame[y1:y2, x1:x2]


                    cv2.rectangle(
                    frame,(x1, y1),(x2, y2),(0, 0, 255),2)
                    extracted_image=self.extractor.extract(cropped_image,'BGR')
                    extracted_image=np.array(extracted_image,dtype='float32')

                    if len(extracted_image.shape) == 1:
                        extracted_image = np.expand_dims(extracted_image, axis=0)
                    

                    D,I=self.IndexIVFPQ.search(extracted_image,k=3)
                    best_score = D[0][0]
                    best_id = I[0][0]
                    
                    if best_score<threshold:
                        text = f"id:{best_id}, score:{conf:.2f}"
                        cv2.putText(frame,text,(x1, y1 - 10),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0, 0, 255),2,cv2.LINE_AA)
            cv2.imshow('frame',frame)
            if cv2.waitKey(1) & 0xFF==ord('q'):
                break
        cv2.destroyAllWindows()
        self.cap.release()



if __name__ == "__main__":
    test = Test("models/osnet_x1_0_imagenet.pth")
    test.main()