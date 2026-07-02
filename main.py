import cv2
from OSNet_Extractor import OSNetFeatureExtractor
from ultralytics import YOLO
import os


class Test:
    def __init__(self, extractor_path):
        self.extractor = OSNetFeatureExtractor(
            model_name="osnet_x1_0",
            checkpoint_path=extractor_path,
            pretrained=False)

        self.model = YOLO("models/yolov8n.pt")

    def save_new_person(self, folder_path, person_id, cropped_image):
        new_id = f"ID{person_id}"

        id_folder = os.path.join(folder_path, new_id)
        os.makedirs(id_folder, exist_ok=True)
        image_path = os.path.join(id_folder, f"{new_id}.jpg")
        success = cv2.imwrite(image_path, cropped_image)
        return new_id

    def main(self):
        cap = cv2.VideoCapture(0)
        id = 0
        threshold = 0.5
        folder_path = "C:/Users/Yusuf/Desktop/Re-ID/gallery/"
        os.makedirs(folder_path, exist_ok=True)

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

                    cropped_image = frame[y1:y2, x1:x2]


                    cv2.rectangle(
                        frame,(x1, y1),(x2, y2),(0, 0, 255),2)

                    if len(os.listdir(folder_path)) == 0:
                        image_id = self.save_new_person(folder_path, id, cropped_image)
                        id += 1

                        text = f"id:{image_id}, score:{conf:.2f}"

                        cv2.putText(frame,text,(x1, y1 - 10),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0, 0, 255),2,cv2.LINE_AA)

                    else:
                        cropped_feature = self.extractor.extract(cropped_image, "BGR")

                        is_find = False
                        best_score = -1
                        best_id = None

                        for person_id in os.listdir(folder_path):
                            person_folder = os.path.join(folder_path, person_id)
                            if not os.path.isdir(person_folder):
                                continue

                            for image_file in os.listdir(person_folder):
                                if not image_file.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                                    continue

                                image_path = os.path.join(person_folder, image_file)

                                gallery_image = cv2.imread(image_path)

                                if gallery_image is None:
                                    continue

                                gallery_feature = self.extractor.extract(gallery_image, "BGR")

                                score = self.extractor.similarity(cropped_feature,gallery_feature)

                                if score > best_score:
                                    best_score = score
                                    best_id = person_id

                        if best_score > threshold:
                            text = f"id:{best_id}, score:{best_score:.2f}"
                            is_find = True

                            cv2.putText(frame,text,(x1, y1 - 10),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0, 0, 255),2,cv2.LINE_AA)

                        else:
                            image_id = self.save_new_person(folder_path, id, cropped_image)
                            id += 1

                            text = f"id:{image_id}, score:new"
                            cv2.putText(frame,text,(x1, y1 - 10),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0, 0, 255),2,cv2.LINE_AA)

            cv2.imshow("Frame", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        cv2.destroyAllWindows()
        cap.release()


if __name__ == "__main__":
    test = Test("models/osnet_x1_0_imagenet.pth")
    test.main()