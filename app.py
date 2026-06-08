import streamlit as st
import cv2
import numpy as np
import pandas as pd

# ====== 1. 網頁介面設定 ======
st.set_page_config(page_title="JRC 自動化測量系統", layout="centered")
st.title("🪨 岩石節理粗糙度 (JRC) 分析系統")
st.markdown("請上傳帶有黑底防護罩與四個彩色定位點的取型器照片。")

# 建立檔案上傳區塊
uploaded_file = st.file_uploader("開啟相機或上傳照片", type=['jpg', 'png', 'jpeg'])

def find_color_center(hsv_image, lower, upper):
    mask = cv2.inRange(hsv_image, lower, upper)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        c = max(contours, key=cv2.contourArea)
        if cv2.contourArea(c) > 200: 
            M = cv2.moments(c)
            if M["m00"] != 0:
                return (int(M["m10"]/M["m00"]), int(M["m01"]/M["m00"]))
    return None

# ====== 2. 當使用者上傳照片後，開始執行運算 ======
if uploaded_file is not None:
    # 將上傳的網頁檔案轉換為 OpenCV 看得懂的格式
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)
    
    st.info("照片讀取成功，正在進行透視扭正與特徵提取...")
    
    processing_scale = 0.5 
    img_resized = cv2.resize(img, None, fx=processing_scale, fy=processing_scale, interpolation=cv2.INTER_AREA)
    hsv_img = cv2.cvtColor(img_resized, cv2.COLOR_BGR2HSV)

    # 尋找定位點
    pt_TL = find_color_center(hsv_img, np.array([0, 100, 100]), np.array([10, 255, 255]))    
    pt_TR = find_color_center(hsv_img, np.array([100, 100, 100]), np.array([130, 255, 255])) 
    pt_BL = find_color_center(hsv_img, np.array([20, 100, 100]), np.array([35, 255, 255]))   
    pt_BR = find_color_center(hsv_img, np.array([35, 50, 50]), np.array([90, 255, 255]))     

    if None not in [pt_TL, pt_TR, pt_BL, pt_BR]:
        src_pts = np.array([pt_TL, pt_TR, pt_BR, pt_BL], dtype="float32")
        px_cm = 100
        real_w, real_h = 12 * px_cm, 1 * px_cm
        pad_x, pad_y = 200, 500
        
        dst_pts = np.array([[pad_x, pad_y], [pad_x + real_w, pad_y], 
                            [pad_x + real_w, pad_y + real_h], [pad_x, pad_y + real_h]], dtype="float32")
        
        M_matrix = cv2.getPerspectiveTransform(src_pts, dst_pts)
        warped = cv2.warpPerspective(img_resized, M_matrix, (real_w + 2*pad_x, real_h + 2*pad_y))
        
        # Otsu 二值化與防塵機制
        gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # 🌟 新增這行：強制將定位點 (pad_y) 以下的區域塗黑，杜絕下半部金屬干擾
        binary[pad_y:, :] = 0
        
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        clean_binary = np.zeros_like(binary) 
        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            cv2.drawContours(clean_binary, [largest_contour], -1, 255, thickness=cv2.FILLED)

        # 抓取座標
        captured_points = []
        visual_img = warped.copy()
        
        for x in range(pad_x, pad_x + real_w):
            for y in range(0, gray.shape[0]): 
                if clean_binary[y, x] == 255: 
                    rx = (x - pad_x) / px_cm
                    ry = (pad_y - y) / px_cm
                    captured_points.append([rx, ry])
                    cv2.circle(visual_img, (x, y), 2, (0, 0, 255), -1) 
                    break

        # ====== 3. 計算 JRC ======
        pts_array = np.array(captured_points)
        x_coords = pts_array[:, 0]
        y_coords = pts_array[:, 1]
        
        dx = np.diff(x_coords)
        dy = np.diff(y_coords)
        
        valid_indices = dx > 0
        dx = dx[valid_indices]
        dy = dy[valid_indices]
        
        L = x_coords[-1] - x_coords[0]
        integral_sum = np.sum((dy**2) / dx)
        z2 = np.sqrt(integral_sum / L) 
        jrc = 32.2 + 32.47 * np.log10(z2) 

        # ====== 4. 將結果渲染到網頁上 ======
        st.success("✅ 運算完成！")
        
        # 顯示三個重點數據 (使用網頁的 Metric 區塊)
        col1, col2, col3 = st.columns(3)
        col1.metric("剖面長度 (cm)", f"{L:.2f}")
        col2.metric("粗糙參數 (Z2)", f"{z2:.4f}")
        col3.metric("JRC 數值", f"{jrc:.2f}")

        # 顯示處理後的照片 (需將 BGR 轉回網頁常用的 RGB)
        visual_rgb = cv2.cvtColor(visual_img, cv2.COLOR_BGR2RGB)
        st.image(visual_rgb, caption="自動化輪廓提取與標定結果", use_column_width=True)
        
        # 提供 CSV 原始點位資料下載
        df = pd.DataFrame(captured_points, columns=["X_cm", "Y_cm"])
        csv = df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="下載原始座標點位 (CSV)",
            data=csv,
            file_name='jrc_coordinates.csv',
            mime='text/csv',
        )

    else:
        st.error("❌ 定位貼紙辨識失敗，請確認四個角落貼紙是否有清楚入鏡。")
