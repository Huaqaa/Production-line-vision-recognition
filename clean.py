import os
import shutil
import time
import logging
from datetime import datetime, timedelta
from dotenv import load_dotenv


logging.basicConfig(
    level=logging.INFO,
    format='[CLEANER] %(asctime)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger("Cleaner")

load_dotenv()
BASE_SAVE_PATH = os.getenv("BASE_SAVE_PATH")

# 預設保留 6 天
try:
    RETENTION_DAYS = int(os.getenv("RETENTION_DAYS", "6"))
except ValueError:
    logger.warning("RETENTION_DAYS 格式錯誤，使用預設值 6 天")
    RETENTION_DAYS = 6

CHECK_INTERVAL = 86400  # 每 24 小時檢查一次

def delete_folders():
    if not BASE_SAVE_PATH or not os.path.exists(BASE_SAVE_PATH):
        logger.warning("掛載點失效或無法存取")
        return
    
    today = datetime.now()
    cutoff_date = today - timedelta(days=RETENTION_DAYS)
    cutoff_date = cutoff_date.replace(hour=0, minute=0, second=0, microsecond=0)

    logger.info(f"開始掃描... 保留日期: {cutoff_date.strftime('%Y-%m-%d')} 之後的檔案")
    logger.info(f"刪除基準: {RETENTION_DAYS} 天前的資料")

    deleted_count = 0
    error_count = 0

    try:
        years = [y for y in os.listdir(BASE_SAVE_PATH) if y.isdigit() and len(y) == 4]
        for year in years:
            year_path = os.path.join(BASE_SAVE_PATH, year)
            if not os.path.isdir(year_path): 
                continue

            months = [m for m in os.listdir(year_path) if m.isdigit() and len(m) == 2]
            for month in months:
                month_path = os.path.join(year_path, month)
                if not os.path.isdir(month_path): 
                    continue

                days = [d for d in os.listdir(month_path) if d.isdigit() and len(d) == 2]
                for day in days:
                    day_path = os.path.join(month_path, day)

                    try:
                        current_date_str = f"{year}-{month}-{day}"
                        current_date = datetime.strptime(current_date_str, "%Y-%m-%d")

                        if current_date < cutoff_date:
                            logger.info(f"刪除過期資料夾: {day_path}")
                            shutil.rmtree(day_path)
                            deleted_count += 1
                    except ValueError as e:
                        logger.error(f"日期格式錯誤 {current_date_str}: {e}")
                        error_count += 1
                    except Exception as e:
                        logger.error(f"刪除失敗 {day_path}: {e}")
                        error_count += 1

                # 清理空的月份資料夾
                try:
                    if not os.listdir(month_path):
                        logger.info(f"刪除空月份資料夾: {month_path}")
                        os.rmdir(month_path)
                except Exception as e:
                    logger.error(f"無法刪除空月份資料夾 {month_path}: {e}")

            # 清理空的年份資料夾
            try:
                if not os.listdir(year_path):
                    logger.info(f"刪除空年份資料夾: {year_path}")
                    os.rmdir(year_path)
            except Exception as e:
                logger.error(f"無法刪除空年份資料夾 {year_path}: {e}")

        logger.info(f"清理完成 - 刪除: {deleted_count} 個資料夾, 錯誤: {error_count} 個")

    except Exception as e:
        logger.error(f"掃描過程發生錯誤: {e}")          

if __name__ == "__main__":
    logger.info("清理服務已啟動 (背景執行中)")
    logger.info(f"保留天數: {RETENTION_DAYS} 天")
    logger.info(f"檢查間隔: {CHECK_INTERVAL} 秒 (每 {CHECK_INTERVAL/3600:.1f} 小時)")

    # 啟動時立即執行一次
    delete_folders()

    # 定期執行
    while True:
        logger.info(f"休眠 {CHECK_INTERVAL} 秒後再次檢查...")
        time.sleep(CHECK_INTERVAL)
        delete_folders()