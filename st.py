import os
import cv2
import time
import urllib
import numpy as np
import pandas as pd
import streamlit as st
from datetime import datetime
from dotenv import load_dotenv
from sqlalchemy import create_engine, text


# --- 1. 資料庫連線設定 ---
load_dotenv()
DB_SERVER = os.getenv("DB_SERVER",)
DB_USER = os.getenv("DB_USER",)
DB_PASSWORD = os.getenv("DB_PASSWORD",)
DB_NAME = "database_name"

def get_db_engine():
    """建立資料庫連線 Engine"""
    params = urllib.parse.quote_plus(os.getenv("DB_PASSWORD", "your_password"))
    conn_str = f"mssql+pyodbc://{DB_USER}:{params}@{DB_SERVER}/{DB_NAME}?driver=ODBC+Driver+18+for+SQL+Server&TrustServerCertificate=yes&Encrypt=no"
    return create_engine(conn_str)

# --- 2. 頁面設定 ---
st.set_page_config(page_title="影像辨識資料修正工具", layout="wide")

# 初始化 Session State
if 'is_checked' not in st.session_state:
    st.session_state['is_checked'] = False
if 'current_full_id' not in st.session_state:
    st.session_state['current_full_id'] = ""
if 'current_img_path' not in st.session_state:
    st.session_state['current_img_path'] = ""
if 'current_version' not in st.session_state:
    st.session_state['current_version'] = "舊版"
if 'search_uid' not in st.session_state: 
    st.session_state['search_uid'] = str(int(time.time()))

# --- 3. 頂部搜尋列 ---
st.markdown("<h3 style='text-align: center;'>📦 產線影像資料查詢與修正</h3>", unsafe_allow_html=True)

# === 關鍵修正 1: Radio Button 放在 Form 外面 ===
# 這樣點選切換版本時，才會觸發重新整理，讓下方的輸入框變更
col_mode_select, _ = st.columns([2, 8])
with col_mode_select:
    version_mode = st.radio(
        "格式版本", 
        options=["舊版", "新版"], 
        horizontal=True,
        key="v_mode_select" 
    )

with st.form(key='search_form'):
    
    
    if version_mode == "舊版":
        # 舊版：顯示 產線代號 輸入框
        c1, c2, c3, c4 = st.columns([2, 1.5, 2, 1], gap="small")
        
        with c1:
            selected_date = st.date_input("選擇日期", datetime.now())
        with c2:
            line_input = st.text_input("產線代號", placeholder="e.g. A, B", help="ID suffix")
        with c3:
            id_input = st.text_input("ID (純數字)", placeholder="輸入 ID", help="ID suffix")
        with c4:
            st.write("") 
            st.write("") 
            submit_btn = st.form_submit_button("Check", type="primary", use_container_width=True)

    else:
        # 新版：選擇日期與輸入完整 ID
        c1, c2, c3 = st.columns([2, 3.5, 1], gap="small")
        
        with c1:
            selected_date = st.date_input("選擇日期", datetime.now())
        with c2:
            id_input = st.text_input("完整 ID", placeholder="輸入完整 ID", help="e.g. 20260123....")
        with c3:
            st.write("") 
            st.write("") 
            submit_btn = st.form_submit_button("Check", type="primary", use_container_width=True)
        
        line_input = ""

# --- 4. 處理按鈕邏輯 ---
if submit_btn:
    # 驗證輸入
    valid_input = False
    if version_mode == "舊版":
        if line_input and id_input: valid_input = True
    else:
        if id_input: valid_input = True 

    if not valid_input:
        st.warning("請輸入完整的查詢條件")
    else:
        year = selected_date.year
        month = selected_date.month
        day = selected_date.day
        base_path =  "/path/to/images/"
        
        # === 路徑組合 ===
         # Legacy：資料夾 = line_input，檔名 = line_input + id_input
        if version_mode == "舊版":
            full_id = f"{line_input}{id_input}"
            filename = f"{full_id}.jpg"
            rel_path = f"{year}/{month:02d}/{day:02d}/{line_input}/{filename}"
        
        else:
            # 完整 ID
            full_id = id_input
            filename = f"{full_id}.jpg"
            
            # 從 ID 第 9 碼取得資料夾名稱
            if len(full_id) >= 9:
                folder_name = full_id[8] # 取得第 9 個字元
                rel_path = f"{year}/{month:02d}/{day:02d}/{folder_name}/{filename}"
            else:
                st.error(f"ID 長度不足 9 碼，無法解析產線代號。輸入 ID: {full_id}")
                st.stop() # 停止執行

        img_path = os.path.join(base_path, rel_path)
        
        # 更新 Session State
        st.session_state['current_img_path'] = img_path
        st.session_state['current_full_id'] = full_id
        st.session_state['is_checked'] = True
        st.session_state['current_version'] = version_mode
        st.session_state['search_uid'] = f"{full_id}_{int(time.time())}"

# --- 5. 顯示內容 (圖片 + 修改區域) ---
if st.session_state['is_checked']:
    
    current_path = st.session_state['current_img_path']
    current_uid_key = st.session_state['search_uid'] 
    query_id = str(st.session_state['current_full_id']) 

    st.divider()

    # === 顯示圖片 ===
    if os.path.exists(current_path):
        img = cv2.imread(current_path)
        if img is not None:
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            st.image(img_rgb, caption=f"[{st.session_state['current_version']}] {current_path.split('/')[-1]}", width=600)
        else:
            st.error(f"Cannot read image: {current_path}")
    else:
        st.info(f" Expected path: {current_path}")
        st.error("Image file not found")

    st.subheader(f"📋 資料庫紀錄 (ID: {query_id})")
    
    engine = get_db_engine()
    
    select_sql = text("""
        SELECT id, col1, col2, col3, col4, col5, total_text
        FROM [table_name]
        WHERE id = :uid
    """)
    
    try:
        with engine.connect() as conn:
            result = conn.execute(select_sql, {"uid": query_id}).fetchall()
            df = pd.DataFrame(result)
        
        if not df.empty:
            st.table(df)
            current_row = df.iloc[0]
            
            st.subheader("資料修正")
            
            # --- Update Callback ---
            def on_update_click(uid, unique_suffix):
                v_col1 = st.session_state.get(f"k_col1_{unique_suffix}")
                v_col2 = st.session_state.get(f"k_col2_{unique_suffix}")
                v_col3 = st.session_state.get(f"k_col3_{unique_suffix}")
                v_col4 = st.session_state.get(f"k_col4_{unique_suffix}")
                v_col5 = st.session_state.get(f"k_col5_{unique_suffix}")
                
                try:
                    p_col3 = float(v_col3) if v_col3 and v_col3.replace('.', '', 1).isdigit() else None
                    p_col5 = int(v_col5) if v_col5 and v_col5.isdigit() else None
                    
                    update_sql = text("""
                        UPDATE SF_CartonRecognition
                        SET [col1] = :col1,
                            [col2] = :col2,
                            [col3] = :col3,
                            [col4] = :col4,
                            [col5] = :col5
                        WHERE [id] = :uid
                    """)
                    
                    eng = get_db_engine()
                    with eng.begin() as conn_update:
                        conn_update.execute(update_sql, {
                            "col1": v_col1 if v_col1 else None,
                            "col2": v_col2 if v_col2 else None,
                            "col3": p_col3,
                            "col4": v_col4 if v_col4 else None,
                            "col5": p_col5,
                            "uid": uid
                        })
                    st.session_state['update_msg'] = ("success", f"id: {uid} update successfully !")
                    
                except Exception as e:
                    st.session_state['update_msg'] = ("error", f"更新失敗: {e}")

            # --- 顯示輸入框 ---
            uc1, uc2, uc3, uc4, uc5 = st.columns(5)
            
            with uc1:
                st.text_input("col1", value=str(current_row['col1'] or ""), key=f"k_col1_{current_uid_key}")
            with uc2:
                st.text_input("col2", value=str(current_row['col2'] or ""), key=f"k_col2_{current_uid_key}")
            with uc3:
                val_size = str(current_row['col3']) if pd.notna(current_row['col3']) else ""
                st.text_input("col3", value=val_size, key=f"k_col3_{current_uid_key}")
            with uc4:
                st.text_input("col4", value=str(current_row['col4'] or ""), max_chars=4, key=f"k_col4_{current_uid_key}")
            with uc5:
                val_col5 = str(current_row['col5']) if pd.notna(current_row['col5']) else ""
                st.text_input("col5", value=val_col5, key=f"k_col5_{current_uid_key}")
            
            if 'update_msg' in st.session_state:
                m_type, m_txt = st.session_state['update_msg']
                if m_type == 'success': st.success(m_txt)
                else: st.error(m_txt)
                del st.session_state['update_msg']

            st.button("update", type="primary", on_click=on_update_click, args=(query_id, current_uid_key))

        else:
            st.warning(f"資料庫中找不到 ID: {query_id} 的紀錄")

    except Exception as e:
        st.error(f"資料庫處理發生錯誤: {e}")