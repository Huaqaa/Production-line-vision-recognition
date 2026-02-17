import os
import re
import cv2
import queue
import urllib
import logging
import threading
import traceback
import unicodedata
import numpy as np
import pandas as pd
from datetime import datetime
from dotenv import load_dotenv
from sqlalchemy import create_engine

from same import init_worker, import_model
from same import ThreadedRTSP, GlobalManager
from same import process_frame, saver_loop
from same import reverse_ocr_rotate

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger(__name__)

os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

def text_processing(lines_list, label, camera_no):
    """
    文字處理函數

    功能：
    1. 從 OCR 結果中提取結構化欄位
    2. 使用正則表達式匹配
    3. 漸進式回退策略（嚴格 -> 寬鬆）
    4. 信心評分系統
    """

    cols = ['id', "camera_no", "timestamp", "col1", "col2", "col3", "col4", "col5", "total_text", "score"]
    data = {col: np.nan for col in cols}
    data['camera_no'] = camera_no
    data['timestamp'] = datetime.now()
    data['score'] = 0


    if not lines_list:
        return pd.DataFrame([data]), data['timestamp']

    # 文字正規化
    raw_lines = [unicodedata.normalize('NFKC', txt.upper()).replace('_', '') for txt in lines_list]
    data['total_text'] = "｜".join(raw_lines)

    re_col1 = re.compile(r'(?:PATTERN1|PATTERN2)\s*[:.\-]*\s*([A-Z0-9-]+)', re.IGNORECASE)

    for line in raw_lines:
        clean_line = line.strip()

        if pd.isna(data['col1']):
            match = re_col1.search(clean_line)
            if match:
                data['col1'] = match.group(1).strip()

        
    score = 0
    if pd.notna(data['col1']): score += 10
    score += len(data['total_text']) * 0.01

    data['score'] = score

    return pd.DataFrame([data]), data['timestamp']

def main():
    """
    主程式
    
    流程：
    1. 載入環境變數
    2. 初始化模型
    3. 連接 RTSP
    4. 啟動辨識迴圈
    """

    # 鏡頭角度，根據現況做調整
    angle = ...

    # 鏡頭編號
    camera_no = ...

    # 偵測標籤
    labels = [...]

    # recognition region ratio
    left_ratio, right_ratio = ..., ...

    # ROI 擴編 
    padding = ...

    # 最小 YOLO 面積
    min_area = ...

    # 文字行合併閾值
    line_threshold = ...

    # 合併模式
    mode = "cluster"

    # import environment variables from .env
    load_dotenv(override=True)
    db_server = os.getenv("DB_SERVER")
    db_user = os.getenv("DB_USER")
    db_password = urllib.parse.quote_plus(os.getenv("DB_PASSWORD"))

    yolo_path = os.getenv("YOLO_PATH")
    det_model_path = os.getenv("DET_MODEL_PATH")
    rec_model_path = os.getenv("REC_MODEL_PATH")
    rtsp = os.getenv("RTSP_PATH")
    base_save_path = os.getenv("BASE_SAVE_PATH")

    # init ocr and yolo models
    manager = GlobalManager()
    init_worker(det=det_model_path, rec=rec_model_path)
    model = import_model(yolo_path)

    # setup database engine and saver thread
    engine = create_engine(f"mssql+pyodbc://{db_user}:{db_password}@{db_server}/<database_name>?driver=ODBC+Driver+18+for+SQL+Server&TrustServerCertificate=yes&Encrypt=no", fast_executemany=True)
    save_q = queue.Queue(maxsize=2048)
    saver_thread = threading.Thread(target=saver_loop, args=(engine, save_q, base_save_path, camera_no), daemon=True)
    saver_thread.start()

    cap = ThreadedRTSP(rtsp)
    if not cap.isOpened(): return

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None: continue
            process_frame(frame, angle, left_ratio, right_ratio, model, labels, manager, save_q, camera_no, padding, min_area, line_threshold, mode, text_processing_func=text_processing)

    except Exception as e:
        logger.info(f'[Error] : {e}')
        traceback.print_exc()
    finally:
        cap.release()
        save_q.put(None)
        saver_thread.join()


if __name__ == "__main__":
    main()

