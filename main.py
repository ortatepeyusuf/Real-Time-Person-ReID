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
        self.extracted_dim=512
        self.baseIndex=faiss.IndexFlatIP(self.extracted_dim)
        self.Index=faiss.IndexIDMap(self.baseIndex)
        self.model = YOLO("models/yolov8n.pt")


    def main(self):
        cap = cv2.VideoCapture(0)
        id = 0
        similarity_threshold=0.7
        text=''

        while True:
            ret, frame = cap.read()

            result = self.model.predict(frame)[0]
            boxes = result.boxes.data.tolist()

            if len(boxes) != 0:
                for box in boxes:
                    x1, y1, x2, y2, conf, _ = box

                    x1 = int(x1)
                    y1 = int(y1)
                    x2 = int(x2)
                    y2 = int(y2)
                    cv2.rectangle(frame,(x1, y1),(x2, y2),(0, 0, 255),2)

                    cropped_image = frame[y1:y2, x1:x2]
                    cropped_feature=np.expand_dims(self.extractor.extract(cropped_image,'BGR'),axis=0).astype('float32')
                    if self.Index.ntotal==0:
                        self.Index.add_with_ids(cropped_feature,np.expand_dims(np.array(id).astype('int64'),axis=0))
                        text=f'id{id}, score:{conf:.2f}'
                        cv2.putText(frame,text,(x1, y1 - 10),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0, 0, 255),2,cv2.LINE_AA)
                        id=id+1

                    else:
                        D,I=self.Index.search(cropped_feature,1)
                        if D[0][0]<similarity_threshold:
                            self.Index.add_with_ids(cropped_feature.astype('float32'),np.expand_dims(np.array(id).astype('int64'),axis=0))
                            text=f'id{id}, score:{conf:.2f}'
                            cv2.putText(frame,text,(x1, y1 - 10),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0, 0, 255),2,cv2.LINE_AA)
                            id=id+1

                        else:
                            text=f'id{I[0][0]}, score:{conf:.2f}'
                            cv2.putText(frame,text,(x1, y1 - 10),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0, 0, 255),2,cv2.LINE_AA)


            cv2.imshow("Frame", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        cv2.destroyAllWindows()
        cap.release()


if __name__ == "__main__":
    test = Test("models/osnet_x1_0_imagenet.pth")
    test.main()