import os

# PHẢI ĐẶT Ở ĐÂY - TRƯỚC KHI IMPORT BẤT KỲ THƯ VIỆN AI NÀO
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"

import json
import time
import io
import logging
import boto3

from PIL import Image
from kafka import KafkaConsumer, KafkaProducer
from kafka.structs import OffsetAndMetadata
from kafka import TopicPartition

from vietocr.tool.predictor import Predictor
from vietocr.tool.config import Cfg

logging.basicConfig(level=logging.INFO)


BATCH_SIZE = 4

# =========================
# INIT MINIO/S3
# =========================
def init_s3():
    return boto3.client(
        's3',
        endpoint_url=os.getenv('MINIO_ENDPOINT', 'http://minio:9000'),
        aws_access_key_id=os.getenv('MINIO_ACCESS_KEY', 'admin'),
        aws_secret_access_key=os.getenv('MINIO_SECRET_KEY', 'Admin@123')
    )

# =========================
# INIT MODEL
# =========================
def init_vietocr():
    config = Cfg.load_config_from_name('vgg_seq2seq')
    config['weights'] = './weights/vgg_seq2seq.pth'
    config['cnn']['pretrained'] = None
    config['device'] = 'cuda:0' # Chạy GPU

    return Predictor(config)

# =========================
# DOWNLOAD & DECODE IMAGE
# =========================
def get_image_from_s3(s3_client, bucket, s3_key):
    try:
        obj = s3_client.get_object(Bucket=bucket, Key=s3_key)
        img_bytes = obj['Body'].read()

        if len(img_bytes) < 50:
            return None

        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        return img
    except Exception as e:
        logging.error(f"S3 Download/Decode error for key {s3_key}: {e}")
        return None

# =========================
# MAIN LOOP
# =========================
def main():
    s3_client = init_s3()
    detector = init_vietocr()
    
    broker = os.getenv("KAFKA_BROKER", "kafka:9092")
    
    consumer = KafkaConsumer(
        "crop-completed",
        bootstrap_servers=[broker],
        group_id="vietocr-group",
        auto_offset_reset="latest",
        enable_auto_commit=False, # Tắt auto commit để quản lý thủ công
        max_poll_records=BATCH_SIZE, # Lấy tối đa 1 batch mỗi lần
        value_deserializer=lambda x: json.loads(x.decode("utf-8"))
    )

    producer = KafkaProducer(
        bootstrap_servers=[broker],
        value_serializer=lambda v: json.dumps(v, ensure_ascii=False).encode("utf-8"),
        acks=1
    )

    logging.info(f"VietOCR worker started (CPU Batching Mode - Size: {BATCH_SIZE})")

    while True:
        # Gom tin nhắn (Đợi tối đa 0.5s để gom đủ batch, nếu ít hơn vẫn chạy)
        msg_pack = consumer.poll(timeout_ms=500, max_records=BATCH_SIZE)
        
        if not msg_pack:
            continue
            
        start_batch_time = time.time()
        
        valid_images = []
        valid_msgs = []
        invalid_msgs = []
        offsets_to_commit = {}

        # 1. Tải toàn bộ ảnh trong Batch từ S3
        for tp, msgs in msg_pack.items():
            for msg in msgs:
                data = msg.value
                bucket = data.get("bucket")
                s3_key = data.get("s3_key")
                
                img = None
                if bucket and s3_key:
                    img = get_image_from_s3(s3_client, bucket, s3_key)
                
                if img is not None:
                    valid_images.append(img)
                    valid_msgs.append((msg, data))
                else:
                    # Ảnh lỗi vẫn phải ghi nhận để gửi message rỗng (tránh lủng file JSON)
                    invalid_msgs.append((msg, data))
                    
                # Ghi nhận offset cao nhất để commit
                offsets_to_commit[tp] = OffsetAndMetadata(msg.offset + 1, None)

        # 2. Chạy OCR MỘT LẦN cho toàn bộ batch ảnh
        recognized_texts = []
        if valid_images:
            start_ocr = time.time()
            # Dùng predict_batch thay vì predict
            recognized_texts = detector.predict_batch(valid_images)
            logging.info(f"Inferenced {len(valid_images)} images in {time.time() - start_ocr:.2f}s")

        # 3. Gửi kết quả của các ảnh hợp lệ đi
        for i, (msg, data) in enumerate(valid_msgs):
            payload = {
                "document_id": data.get("document_id"),
                "page": data.get("page"),
                "box_id": data.get("box_id"),
                "original_image": data.get("original_image"),
                "total_boxes": data.get("total_boxes"),
                "coordinates": data.get("coordinates"),
                "recognized_text": recognized_texts[i],
                "timestamp": time.time()
            }
            producer.send("ocr-completed", value=payload)

        # 4. Xử lý các ảnh bị lỗi (Gửi text rỗng để service Reconstruct không bị kẹt)
        for msg, data in invalid_msgs:
            payload = {
                "document_id": data.get("document_id"),
                "page": data.get("page"),
                "original_image": data.get("original_image"),
                "box_id": data.get("box_id"),
                "total_boxes": data.get("total_boxes"),
                "coordinates": data.get("coordinates", []),
                "recognized_text": "", # TEXT RỖNG
                "timestamp": time.time()
            }
            producer.send("ocr-completed", value=payload)

        producer.flush()

        # 5. Commit Kafka
        if offsets_to_commit:
            consumer.commit(offsets=offsets_to_commit)

        logging.info(f"Batch processed {len(valid_msgs) + len(invalid_msgs)} items in {time.time() - start_batch_time:.2f}s")

if __name__ == "__main__":
    main()