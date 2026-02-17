import os
import cv2
import time
import imutils
import logging
import threading
import traceback
import numpy as np
import pandas as pd
from typing import Callable
from ultralytics import YOLO
from sqlalchemy import text as sql_text
from rapidocr_onnxruntime import RapidOCR

logger = logging.getLogger(__name__)

def init_worker(det, rec):
    """
    初始化 OCR 引擎
    """
    global ocr_engine
    ocr_engine = RapidOCR(det_model_path=det, rec_model_path=rec)

def import_model(yolo_path):
    """
    匯入 YOLO 模型
    """
    model = YOLO(yolo_path)
    return model

class ThreadedRTSP:
    """
    非阻塞式 RTSP 串流擷取類別
    """
    def __init__(self, src):
        """
        建立 RTSP 連線、啟動背景更新 thread、等待第一張 frame
        """

        self.src = src
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|timeout;10000"

        if src is None:
            logger.info("[嚴重錯誤] RTSP 網址為 None，請檢查 .env 檔案！")
            self.status = False
            self.cap = None
            return

        self.cap = cv2.VideoCapture(self.src)

        if not self.cap.isOpened():
            logger.info(f"[Error] 無法開啟攝影機: {src}")
            self.status = False
        else:
            self.status = True

        self.frame = None
        self.lock = threading.Lock()
        self.stop_event = False

        self.t = threading.Thread(target=self._update, daemon=True)
        self.t.start()
        
        logger.info(f"正在連線 {src} ...")
        while self.status and self.frame is None:
            time.sleep(0.01)
        
        if self.status:
            logger.info("連線成功！開始接收串流。")
        else:
            logger.info("連線失敗。")

    def _update(self):
        """
        背景執行緒：持續擷取影格
        """
        while not self.stop_event:
            if self.cap is None or not self.cap.isOpened():
                self.status = False
                logger.warning(f"RTSP 連線斷開，嘗試重連: {self.src}")
                time.sleep(2)
                try:
                    self.cap = cv2.VideoCapture(self.src)
                    if self.cap.isOpened():
                        logger.info("RTSP 重連成功！")
                        self.status = True
                    else:
                        continue
                except Exception as e:
                    logger.error(f"重連發生錯誤: {e}")
                    continue

            ret, frame = self.cap.read()
            
            if ret:
                with self.lock:
                    self.frame = frame
                    self.status = True
            else:
                logger.warning("無法讀取 Frame (可能訊號中斷)，重置連線...")
                self.frame = None
                self.status = False
                if self.cap:
                    self.cap.release()
                self.cap = None
                time.sleep(1)

    def read(self):
        """
        讀取最新影格
        """
        with self.lock:
            if self.status and self.frame is not None:
                return True, self.frame.copy()
            return False, None
    
    def release(self):
        """
        釋放資源
        """
        self.stop_event = True
        if hasattr(self, 't'):
            self.t.join()
        if self.cap is not None:
            self.cap.release()

    def isOpened(self):
        """
        檢查連線狀態
        """
        return self.status
     
class SingleObjectTracker:
    """
    追蹤單一物件的辨識結果
    - 持續更新，保留最佳辨識結果
    - 使用信心評分系統
    - 支援投票機制
    """

    def __init__(self, track_id, initial_label, initial_conf):
        self.id = track_id
        self.label_scores = {initial_label: initial_conf}
        self.all_results = []
        self.best_lines = []     # 目前為止辨識到最完整的文字
        self.best_conf = 0.0    # 對應的信心度 (ocr)
        self.best_score = -1.0
        self.best_area = 0
        self.has_entered = False # 標記是否曾經進入紅區
        self.best_roi = None    # 暫存最佳當下的 ROI 圖片
        self.best_full_img = None # 暫存最佳當下的大圖

    def update(self, lines_list, conf, roi, full_img, label, text_processing_func, came_no, yolo_area):
        """
        持續更新策略：
        1. 如果新文字比舊文字長 -> 更新 (視為內容更完整)
        2. 如果長度一樣，但信心度更高 -> 更新
        """
        if label in self.label_scores:
            self.label_scores[label] += conf
        else:
            self.label_scores[label] = conf

        try:
            df, _ = text_processing_func(lines_list, came_no)
            current_score = df.iloc[0]['score']
            self.all_results.append({
                'df': df,
                'conf': conf,
                'score': df.iloc[0]['score'],
                'lines': lines_list
            })
        except Exception:
            current_score = 0
        
        if current_score > self.best_score or (current_score == self.best_score and conf > self.best_conf):
            self.best_lines = lines_list
            self.best_conf = conf
            self.best_score = current_score
            self.best_area = yolo_area
            self.best_roi = roi.copy()
            self.best_full_img = full_img.copy()
            return True, current_score
        return False, current_score

    def get_best_label(self):
        """
        取得得分最高的標籤
        """
        if not self.label_scores: return "other"
        return max(self.label_scores, key=self.label_scores.get)

    def get_result(self):
        """
        取得最佳辨識結果
        """
        return self.best_lines, self.best_conf, self.best_roi, self.best_full_img, self.get_best_label(), self.best_area

    def get_voted_reuslts(self):
        """
        
        """
        if not self.all_results:
            return self.get_result()
        votes = {
            'col1': {},
            'col2': {},
            'col3': {},
            'col4': {},
            'col5': {}
        }

        for result in self.all_results:
            df = result['df']
            weight = result['conf'] * result['score']
            
            for col in votes.keys():
                val = df.iloc[0].get(col)
                if pd.notna(val):
                    val_str = str(val)
                    if val_str in votes[col]:
                        votes[col][val_str] += weight
                    else:
                        votes[col][val_str] = weight

        final_data = self.best_lines, self.best_conf, self.best_roi, self.best_full_img, self.get_best_label(), self.best_area

        best_df = None
        for result in self.all_results:
            if result['score'] == self.best_score:
                best_df = result['df'].copy()
                break
        
        if best_df is not None:
            for col, vote_dict in votes.items():
                if vote_dict:
                    best_val = max(vote_dict, key=vote_dict.get)
                    best_df.loc[0, col] = best_val
        
        return final_data, best_df

class GlobalManager:
    """
    管理所有追蹤中的物件
    
    - 物件追蹤與更新
    - 定時自動儲存
    - 避免重複處理
    """
    def __init__(self):
        self.trackers = {}
        self.processed_ids = set() 
        self.pending_saves = {}

    def update_tracker(self, track_id, lines_list, conf, roi, full_img, label, text_processing_func, came_no, yolo_area):
        """
        更新或建立追蹤器
        """
        if track_id in self.processed_ids:
            return None

        if track_id not in self.trackers:
            self.trackers[track_id] = SingleObjectTracker(track_id, label, conf)

        updated, score = self.trackers[track_id].update(lines_list, conf, roi, full_img, label, text_processing_func, came_no, yolo_area)
        
        if updated:
            display_text = " ".join(lines_list)
            current_best_label = self.trackers[track_id].get_best_label()
            logger.info(f"ID:{track_id} 更新最佳紀錄 (Score: {score:.2f}, Label: {current_best_label}): {display_text}")

        return self.trackers[track_id]

    
    def finalize_tracker(self, track_id):
        """
        當物件離開紅區時，進行儲存
        """
        if track_id in self.processed_ids or track_id not in self.trackers:
            return None

        if track_id in self.pending_saves:
            return None

        tracker = self.trackers[track_id]
        if not tracker.best_lines: # 如果有追蹤到但沒辨識出文字
            self.processed_ids.add(track_id)
            del self.trackers[track_id]
            return None

        self.pending_saves[track_id] = {
            'tracker': tracker,
            'timestamp': time.time()
        }

        return None
    
    def get_confirmed_saves(self, timeout=2.0):
        """
        取得倒數完成的儲存項目
        """
        current_time = time.time()
        confirmed = []
        
        for track_id in list(self.pending_saves.keys()):
            item = self.pending_saves[track_id]
            if current_time - item['timestamp'] > timeout:
                confirmed.append(item['tracker'].get_result())
                self.processed_ids.add(track_id)
                del self.pending_saves[track_id]
                del self.trackers[track_id]
        
        return confirmed

def reverse_ocr_rotate(num_str):
    """
    處理 OCR 將字元自動倒轉讀取的情況
    e.g. 0096 -> 6900 、0068 -> 8600
    """
    rotate_map = {'0':'0', '1':'1', '6':'9', '8':'8', '9':'6'}
    reversed_str = num_str[::-1]
    corrected = "".join([rotate_map[d] for d in reversed_str])
    return corrected

def combined_img(img1, img2):
    """
    合併圖片 -
    左圖為箱子在偵測區域的即時畫面
    右圖為該箱子的YOLO框 (ROI)
    """
    if len(img1.shape) == 2:
        img1 = cv2.cvtColor(img1, cv2.COLOR_GRAY2BGR)
    if len(img2.shape) == 2:
        img2 = cv2.cvtColor(img2, cv2.COLOR_GRAY2BGR)
    max_h = max(img1.shape[0], img2.shape[0])
    img1 = cv2.resize(img1, (int(img1.shape[1] * max_h / img1.shape[0]), max_h))
    img2 = cv2.resize(img2, (int(img2.shape[1] * max_h / img2.shape[0]), max_h))
    return np.hstack((img1, img2))

def merge_ocr_lines(ocr_res, line_threshold, mode='legacy'):

    """
    合併 OCR 辨識出的文字
    參數:
        - ocr_res : OCR 結果
        - line_threshold : Y軸間距閥值
        - mode: 'legacy' 或 'cluster'
        'legacy'  ->  (依賴 y_min 對齊)，其他產線預設使用此模式。
        'cluster' -> (依賴中心點 y_center 平均值對齊)，專門解決文字上下跳動的問題。
    """

    def convert_position_to_bbox(position):
        if isinstance(position, np.ndarray):
            position = position.tolist()
        elif not isinstance(position, list):
            raise TypeError(f"Unexpected position type: {type(position)}")

        if len(position) == 4 and all(isinstance(p, list) and len(p) == 2 for p in position):
            x_min = min(p[0] for p in position)
            y_min = min(p[1] for p in position)
            x_max = max(p[0] for p in position)
            y_max = max(p[1] for p in position)
            return (x_min, y_min, x_max, y_max)
        else:
            raise ValueError(f"Invalid position format: {position}")
    
    if not ocr_res: return []

    if mode == 'legacy':
        sorted_res = sorted(ocr_res, key=lambda x: (convert_position_to_bbox(x[0])[1], convert_position_to_bbox(x[0])[0]))

        current_line = []
        merged_results = []
        current_y = None

        for res in sorted_res:
            box_points, text, conf = res[0], res[1].strip(), res[2]
            try:
                x1, y1, x2, y2 = convert_position_to_bbox(box_points)
            except: continue

            if current_y is None:
                current_y = y1
                current_line.append((x1, text, conf))
            else:
                if abs(y1 - current_y) <= line_threshold: # 判定為同一行
                    current_line.append((x1, text, conf))
                else:
                    # 結算上一行
                    sorted_line = sorted(current_line, key=lambda t: t[0])
                    merged_text = " ".join([t[1] for t in sorted_line])
                    avg_conf = sum([t[2] for t in sorted_line]) / len(sorted_line)
                    merged_results.append((merged_text, avg_conf))
                    
                    # 開新行
                    current_line = [(x1, text, conf)]
                    current_y = y1

        if current_line:
            sorted_line = sorted(current_line, key=lambda t: t[0])
            merged_text = " ".join([t[1] for t in sorted_line])
            avg_conf = sum([t[2] for t in sorted_line]) / len(sorted_line)
            merged_results.append((merged_text, avg_conf))

        return merged_results

    elif mode == 'cluster':
        boxes = []
        for res in ocr_res:
            box_points, text, conf = res[0], res[1].strip(), res[2]
            try:
                x1, y1, x2, y2 = convert_position_to_bbox(box_points)
                cy = (y1 + y2) / 2
                boxes.append({'x1': x1, 'cy': cy, 'text': text, 'conf': conf})
            except: continue
        
        boxes.sort(key=lambda b: b['cy'])
        
        if not boxes: return []

        merged_results = []
        current_row = [boxes[0]]

        for i in range(1, len(boxes)):
            box = boxes[i]
            avg_row_cy = sum(b['cy'] for b in current_row) / len(current_row)
            if abs(box['cy'] - avg_row_cy) <= line_threshold:
                current_row.append(box)
            else:

                current_row.sort(key=lambda b: b['x1'])
                merged_text = " ".join([b['text'] for b in current_row])
                avg_conf = sum([b['conf'] for b in current_row]) / len(current_row)
                merged_results.append((merged_text, avg_conf))
                current_row = [box]


        if current_row:
            current_row.sort(key=lambda b: b['x1'])
            merged_text = " ".join([b['text'] for b in current_row])
            avg_conf = sum([b['conf'] for b in current_row]) / len(current_row)
            merged_results.append((merged_text, avg_conf))

        return merged_results
    
    else:
        return []

def import_database(engine, df_row):
    """
    將辨識結果寫入資料庫
    """
    row = df_row.iloc[0]
    params = {
        'id': row.get('id'),
        'camera_no': int(row.get('camera_no')) if pd.notna(row.get('camera_no')) else None,
        'timestamp': row.get('timestamp'),
        'col1': row.get('col1'),
        'col2': row.get('col2'),
        'col3': row.get('col3'),
        'col4': row.get('col4'),
        'col5': int(row.get('col5')) if pd.notna(row.get('col5')) else None,
        'total_text': row.get('total_text'),
        'img_path': row.get('img_path')
    }

    for k, v in params.items():
        if pd.isna(v): params[k] = None

    # 判斷該筆資料是否已存在於資料表中，
    sql = sql_text("""
    IF NOT EXISTS (
        SELECT 1 FROM [table_name] 
        WHERE [col4] = :col4 
          AND [col5] = :col5
          AND [timestamp] > DATEADD(minute, -5, GETDATE())
    )
    BEGIN
        INSERT INTO [table_name]
        (id, camera_no, timestamp, col1, col2, col3, col4, col5, total_text, img_path)
        VALUES 
        (:id, :camera_no, :timestamp, :col1, :col2, :col3, :col4, :col5, :total_text, :img_path)
    END
    """)

    try:
        with engine.begin() as conn: # 自動 commit / rollback
            result = conn.execute(sql, params)

            if result.rowcount > 0:
                return True
            else:
                return False
    except Exception as e:
        logger.error(f"[import_database] Error: {e}")
        return False

def saver_loop(engine, save_q, base_save_path: str, camera_no: str):
    """
    資料庫儲存執行緒

    - 從佇列取出辨識結果
    - 產生唯一 ID
    - 儲存影像與資料
    - 批次寫入資料庫
    """

    detection_id = 0
    current_yyyymm_tracker = None
    prefix_len = 8 + len(camera_no)
    sql_start_pos = prefix_len + 1

    while True:
        try:
            item = save_q.get()
            if item is None:
                save_q.task_done()
                break
            df_row, dt, img, _ = item

            this_yyyymm = f"{dt.year}{dt.month:02d}"

            # 每月重製 ID
            if this_yyyymm != current_yyyymm_tracker:
                logger.info(f"[Saver] New month detected ({this_yyyymm}), querying Max ID...")
                try:
                    max_id_query = sql_text(f"""
                    SELECT MAX(CAST(SUBSTRING(id, {sql_start_pos}, LEN(id)) AS BIGINT))
                    FROM [table_name]
                    WHERE id LIKE '{this_yyyymm}%' 
                    AND SUBSTRING(id, 9, {len(camera_no)}) = '{camera_no}'
                    AND ISNUMERIC(SUBSTRING(id, {sql_start_pos}, LEN(id))) = 1
                    """)

                    with engine.connect() as conn:
                        max_id_res = conn.execute(max_id_query).scalar()

                    if max_id_res is not None:
                        detection_id = int(max_id_res)
                        logger.info(f"[Saver] Continuing from ID sequence: {detection_id}")
                    else:
                        detection_id = 0
                        logger.info(f"[Saver] No record for {this_yyyymm}, starting from 0")

                except Exception as e:
                    logger.error(f"[Saver] ID query failed: {e}")
                    detection_id = 0

                current_yyyymm_tracker = this_yyyymm

            next_detection_id = detection_id + 1

            # 每日自動建儲存圖片的資料夾
            yyyy = dt.year
            mm = f"{dt.month:02d}"
            dd = f"{dt.day:02d}"

            current_id_str = f"{yyyy}{mm}{dd}{camera_no}{next_detection_id}"
            date_dir_str = f"{yyyy}/{mm}/{dd}"
            img_dir = os.path.join(base_save_path, date_dir_str, camera_no)
            
            if not os.path.exists(img_dir):
                os.makedirs(img_dir, exist_ok=True)

            # 儲存影像
            cv2.putText(img, current_id_str, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 3.5, (255, 255, 255), 3)
            img_filename = f'{current_id_str}.jpg'
            img_path = os.path.join(img_dir, img_filename)

            new_df_row = df_row.copy()
            new_df_row['id'] = current_id_str
            new_df_row['img_path'] = img_path.replace(base_save_path, '')

            if 'score' in new_df_row.columns:
                new_df_row = new_df_row.drop(columns=['score'])

            # 寫入 DB
            flag = import_database(engine, new_df_row)
            
            if flag:
                # 只有寫入成功才推進 ID
                detection_id = next_detection_id
                cv2.imwrite(img_path, img)
                logger.info(f"[Saver] 成功儲存: {current_id_str}")
            else:
                logger.warning(f"[Saver] ID {current_id_str} 寫入跳過 (DB已存在或失敗)，ID 不推進")

        except Exception as e:
            logger.info(f'[Server] error : {e}')
            traceback.print_exc()
        finally:
            try:
                save_q.task_done()
            except ValueError:
                pass

def process_frame(frame, angle, left_ratio, right_ratio, model, labels, manager, save_q, came_no, padding, min_area, line_threshold, mode, text_processing_func: Callable):
    """
    處理單一影格
    
    流程：
    1. 旋轉影格
    2. YOLO 偵測
    3. OCR 辨識
    4. 文字處理
    5. 儲存結果
    """

    detect_frame = frame.copy()
    rotated_frame = imutils.rotate_bound(detect_frame, angle)
    # prod = 'jap' if came_no == '2' else 'usa'

    clean_rotated = rotated_frame.copy()

    h, w = rotated_frame.shape[:2]
    # 定義紅區範圍 (X軸區間)
    zone_start, zone_end = int(w * left_ratio), int(w * right_ratio)
    
    # 畫出紅區邊界
    cv2.line(rotated_frame, (zone_start, 0), (zone_start, h), (0, 0, 255), 2)
    cv2.line(rotated_frame, (zone_end, 0), (zone_end, h), (0, 0, 255), 2)

    # YOLO Tracking
    results = model.track(rotated_frame, persist=True, verbose=False, tracker="custom_bytetrack.yaml")
    
    current_inside_ids = set()

    if results and results[0].boxes.id is not None:
        boxes = results[0].boxes
        ids = boxes.id.cpu().numpy().astype(int)
        xyxys = boxes.xyxy.cpu().numpy().astype(int)
        clss = boxes.cls.cpu().numpy().astype(int)
        names = results[0].names
        confs = boxes.conf.cpu().numpy()

        # 處理每個偵測到的物件
        for i, track_id in enumerate(ids):
            label = names[clss[i]]
            if label == "other":
                x1, y1, x2, y2 = xyxys[i]
                cv2.rectangle(rotated_frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                roi_part = rotated_frame[y1:y2, x1:x2]
                if roi_part.size > 0:
                    blurred_part = cv2.GaussianBlur(roi_part, (99, 99), 0)
                    rotated_frame[y1:y2, x1:x2] = blurred_part
                    clean_rotated[y1:y2, x1:x2] = blurred_part

        for i, track_id in enumerate(ids):
            label = names[clss[i]]
            conf = confs[i]
            # logger.info(f'Prod = {prod}, label = {label}, conf = {conf:.2f}')

            # 過濾標籤與 YOLO 信心度
            if label == '<label>': continue
            if label not in labels: continue
            if conf < 0.2: continue

            x1, y1, x2, y2 = xyxys[i]
            yolo_area = (x2- x1) * (y2 - y1)

            if yolo_area < min_area: 
                cv2.rectangle(rotated_frame, (x1, y1), (x2, y2), (128, 128, 128), 1)
                continue
            
            # 檢查是否在紅區內
            if (x1 > zone_start) and (x2 < zone_end):
                current_inside_ids.add(track_id)
                cv2.rectangle(rotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                # 擷取 ROI
                roi_x1 = max(0, x1 - padding)
                roi_y1 = max(0, y1 - padding)
                roi_x2 = min(w, x2 + padding)
                roi_y2 = min(h, y2 + padding)

                roi = clean_rotated[roi_y1:roi_y2, roi_x1:roi_x2]
                if roi.size == 0: continue

                roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

                # 3. 執行 OCR
                ocr_results, _ = ocr_engine(roi_gray, use_cls=False)
                if ocr_results:
                    lines = [line for line in ocr_results if line[2] > 0.5]
                    if lines:
                        merged_lines = merge_ocr_lines(lines, line_threshold, mode)
                        lines_text_list = [m[0] for m in merged_lines]
                        average_conf = sum([line[1] for line in merged_lines]) / len(merged_lines)
                        manager.update_tracker(track_id, lines_text_list, average_conf, roi, rotated_frame, label, text_processing_func, came_no, yolo_area)
            
            else:
                cv2.rectangle(rotated_frame, (x1, y1), (x2, y2), (0, 0, 255), 1)

    # 處理離開紅區的物件
    active_tracker_ids = list(manager.trackers.keys())
    for t_id in active_tracker_ids:
        if t_id not in current_inside_ids:
            manager.finalize_tracker(t_id)      

     # 取得確認的儲存項目
    confirmed_saves = manager.get_confirmed_saves(timeout=2.0)

    for result in confirmed_saves:
        lines, conf, best_roi, best_full, saved_label, saved_area = result
        logger.info(f"ID 倒數結束，準備送入資料庫佇列: {lines}")

        combined = combined_img(best_full, best_roi)
        try:
            df, dt = text_processing_func(lines, saved_label, came_no=came_no)
            save_q.put((df, dt, combined, saved_area))
        except Exception as e:
            logger.warning(f"text_processing failed for confirmed save: {e}")

    # cv2.imshow('detect', cv2.resize(rotated_frame, None, fx=resize_ratio, fy=resize_ratio))