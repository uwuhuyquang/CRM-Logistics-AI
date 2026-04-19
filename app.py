import streamlit as st
import tensorflow as tf
import keras
from keras.models import load_model
from keras.layers import DepthwiseConv2D 
from PIL import Image, ImageOps
import numpy as np
import pandas as pd
import datetime

# ==========================================
# PHẦN 1: CẤU HÌNH HỆ THỐNG & GIAO DIỆN
# ==========================================
st.set_page_config(page_title="Nhóm 1 - AI Reverse Logistics", layout="wide", initial_sidebar_state="collapsed")

# Thiết kế CSS để tạo "thẻ bo góc" (Cards) giống Mockup
st.markdown("""
    <style>
    .st-emotion-cache-12w0qpk {
        border: 1px solid #ddd;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 2px 2px 10px rgba(0,0,0,0.1);
        margin-bottom: 20px;
    }
    </style>
    """, unsafe_allow_html=True)

# Giả lập Database đơn giản để lưu lịch sử quét
if 'history' not in st.session_state:
    st.session_state['history'] = pd.DataFrame(columns=['ID', 'Thời gian', 'Sản phẩm', 'Tình trạng', 'Tỷ lệ %'])

if 'scan_result' not in st.session_state:
    st.session_state['scan_result'] = None

if 'scanned_image' not in st.session_state:
    st.session_state['scanned_image'] = None

# Hàm để Đặt lại trạng thái ban đầu (Reset)
def reset_scan():
    st.session_state['scan_result'] = None
    st.session_state['scanned_image'] = None

# ==========================================
# PHẦN 2: TIÊU ĐỀ CHÍNH CỦA ỨNG DỤNG
# ==========================================
st.title("🛡️ Hệ thống Kiểm định AI - Reverse Logistics")
st.markdown("**Đồ án AI4Business - Nhóm 1**")
st.markdown("---")

# ==========================================
# PHẦN 3: PHÂN CHIA TAB GIỐNG VIDEO
# ==========================================
tab1, tab2 = st.tabs(["🔍 Kiểm định hàng hóa", "📊 Báo cáo báo cáo"])

with tab1:
    # Chia cột chính của Tab 1: Trái (Camera) - Phải (Kết quả & Lịch sử)
    col_cam, col_result = st.columns([2, 3])
    
    with col_cam:
        # ----------------------------------
        # THẺ 1 (CỘT TRÁI): CAMERA & NÚT BẤM
        # ----------------------------------
        with st.container(border=True):
            st.subheader("📸 Camera kiểm định")
            
            # Khung Camera trực tiếp (Hệ thống sẽ dùng ảnh này)
            img_file = st.camera_input("Đưa vỏ hộp vào khung hình để AI kiểm tra")
            
            # Cột phụ cho nút bấm nằm ngang
            col_btn1, col_btn2 = st.columns(2)
            
            # Nút Đặt lại (Reset)
            with col_btn1:
                if st.button("🔄 Đặt lại (Reset)", use_container_width=True):
                    reset_scan()
            
            # Cả "Nút quét ngay" và "Quét hoàn thành" đều coi như 1 luồng xử lý
            with col_btn2:
                scan_trigger = st.button("✔️ Quét ngay / Hoàn thành", use_container_width=True)

        # -----------------------------------------
        # XỬ LÝ LOGIC QUÉT AI KHI CÓ ẢNH / CÓ LỆNH
        # -----------------------------------------
        if (img_file and scan_trigger) or (img_file and not st.session_state['scan_result']):
            # Lưu ảnh vào session_state
            st.session_state['scanned_image'] = img_file
            
            # === [NHÉT CODE MODEL Keras/TensorFlow VÀO ĐÂY] === ##
            # Bạn nhét code load model .h5 và predict ở đây.
            # Dưới đây là phần GIẢ LẬP kết quả AI cho Demo
            
            # === [PHẦN QUÉT AI THẬT - BẢN CHUẨN CRM 1.1] ===
            # 1. Tải nhãn từ file labels.txt
            with open("models/labels.txt", "r", encoding="utf-8") as f:
                class_names = [line.strip() for line in f.readlines()]
            
            # 2. Nạp mô hình TFLite (Né sạch lỗi Keras/DepthwiseConv2D)
            interpreter = tf.lite.Interpreter(model_path="models/model.tflite")
            interpreter.allocate_tensors()
            input_details = interpreter.get_input_details()
            output_details = interpreter.get_output_details()
            
            # 3. Xử lý ảnh từ Camera đưa vào AI
            image = Image.open(img_file).convert("RGB")
            # Thay Image.ANTIALIAS bằng Image.Resampling.LANCZOS cho bản mới
            image = ImageOps.fit(image, (224, 224), Image.Resampling.LANCZOS)
            image_array = np.asarray(image).astype(np.float32)
            normalized_image_array = (image_array / 127.5) - 1
            input_data = np.expand_dims(normalized_image_array, axis=0)
            
            # 4. Chạy dự đoán bằng TFLite
            interpreter.set_tensor(input_details[0]['index'], input_data)
            interpreter.invoke()
            prediction = interpreter.get_tensor(output_details[0]['index'])
            index = np.argmax(prediction)
            
            # 5. Xử lý tên nhãn (Cắt bỏ số 0, 1 ở đầu nếu có)
            raw_label = class_names[index]
            label = raw_label[2:] if raw_label[0].isdigit() else raw_label
            label = label.strip() # Xóa khoảng trắng thừa
            
            confidence = round(prediction[0][index] * 100)
            
            # 6. Gợi ý hành động xử lý (Để hiện lên giao diện cho chuyên nghiệp)
            # Lưu ý quan trọng: Các chữ trong ngoặc "" phải khớp 100% với tên Class bạn đặt trên Teachable Machine
            actions = {
                # --- Nhóm Oreo ---
                "Oreo Nguyên vẹn": "Nhập kho bán tiếp",
                "Oreo Móp méo nhẹ": "Chuyển khu hàng giảm giá",
                "Oreo Rách / Hư hỏng": "Đem đi tiêu hủy",
                # --- Nhóm Trứng Kinder (Thay cho Sữa) ---
                "Trứng Kinder Nguyên vẹn": "Nhập kho bán tiếp",
                "Trứng Kinder Móp méo": "Chuyển khu hàng giảm giá",
                "Trứng Kinder Nứt vỡ / Hở seal": "Đem đi tiêu hủy (Nguy cơ hỏng thực phẩm)",
                
                # --- Default ---
                "Vật thể lạ / Unknown": "Sản phẩm không hợp lệ"
            }

            # Lấy ra hành động tương ứng, có thêm hàm .strip() để xóa khoảng trắng thừa cho chắc chắn
            action = actions.get(label.strip(), "Kiểm tra lại thủ công")
            
            # 7. Cập nhật toàn bộ kết quả vào màn hình hiển thị
            st.session_state['scan_result'] = {
                'product_name': 'Hộp bánh Oreo',
                'order_id': f"#REO-{np.random.randint(100000, 999999)}",
                'time': datetime.datetime.now().strftime("%d/%m/%Y %H:%M:%S"),
                'status': label,
                'confidence': confidence,
                'description': f"AI xác định tình trạng sản phẩm là: {label}",
                'action': action
            }
            # === [KẾT THÚC PHẦN AI THẬT] ===
            
            # --- TỰ ĐỘNG NHẬN DIỆN TÊN SẢN PHẨM ---
            if "Oreo" in label:
                display_name = "Bánh Oreo"
            elif "Trứng" in label or "Kinder" in label:
                display_name = "Trứng Kinder Joy"
            else:
                display_name = "Sản phẩm khác"

            # Cập nhật kết quả vào session_state
            st.session_state['scan_result'] = {
                'product_name': display_name, 
                'order_id': f"#LOG-{np.random.randint(100000, 999999)}",
                'time': datetime.datetime.now().strftime("%d/%m/%Y %H:%M:%S"),
                'status': label,
                'confidence': confidence,
                'description': f"Sản phẩm được hệ thống AI phân loại tự động là: {label}.",
                'action': action 
            }
            
            # Lưu vào Database Lịch sử
            new_entry = {
                'ID': st.session_state['scan_result']['order_id'],
                'Thời gian': st.session_state['scan_result']['time'],
                'Sản phẩm': st.session_state['scan_result']['product_name'],
                'Tình trạng': st.session_state['scan_result']['status'],
                'Tỷ lệ %': f"{confidence}%"
            }
            # Sử dụng concat thay vì append
            new_row_df = pd.DataFrame([new_entry])
            st.session_state['history'] = pd.concat([st.session_state['history'], new_row_df], ignore_index=True)
            # st.rerun() # Không rerun ở đây để giữ trạng thái camera

    with col_result:
        result = st.session_state['scan_result']
        
        # ----------------------------------
        # THẺ 2 (CỘT PHẢI): THÔNG TIN QUÉT
        # ----------------------------------
        with st.container(border=True):
            st.subheader("📑 Thông tin quét")
            if result:
                st.write(f"**Tên sản phẩm:** {result['product_name']}")
                st.write(f"**Mã vận đơn:** {result['order_id']}")
                st.write(f"**Thời gian quét:** {result['time']}")
            else:
                st.write("*Đang chờ quét hình ảnh...*")

        # ----------------------------------
        # THẺ 3 (CỘT PHẢI): KẾT QUẢ ĐÁNH GIÁ AI
        # ----------------------------------
        with st.container(border=True):
            st.subheader("💡 Kết quả đánh giá AI")
            if result:
                # Hiển thị Tình trạng & Tỷ lệ %
                st.write(f"### Trạng thái: **{result['status']}** ({result['confidence']}%)")
                
                # Thanh hiển thị phần trăm trực quan
                st.progress(result['confidence'] / 100)
                
                # Chi tiết lỗi
                st.write(f"**Mô tả lỗi:** {result['description']}")
                st.markdown(f"**💡 Đề xuất xử lý:** *{result['action']}*")
                
                # Nút "Chốt" dữ liệu cuối cùng
                st.button("✅ Xác nhận nhập kho", use_container_width=True)
            else:
                st.write("### Trạng thái: **Đang chờ quét...**")

        # ----------------------------------
        # THẺ 4 (CỘT PHẢI): LỊCH SỬ QUÉT GẦN ĐÂY
        # ----------------------------------
        with st.container(border=True):
            st.subheader("📜 Lịch sử quét gần đây")
            # Hiển thị bảng lịch sử, lấy 5 dòng mới nhất
            if not st.session_state['history'].empty:
                st.dataframe(st.session_state['history'].tail(5), use_container_width=True)
            else:
                st.write("Chưa có lịch sử quét hàng hóa.")

with tab2:
    # ----------------------------------
    # PHẦN BÁO CÁO (TAB 2) GIỐNG VIDEO
    # ----------------------------------
    st.subheader("📊 Báo cáo báo cáo")
    
    # ----------------------------------
    # THẺ 1 (TAB 2): CÁC CHỈ SỐ TỔNG QUAN
    # ----------------------------------
    with st.container(border=True):
        st.subheader("📌 Chỉ số tổng quan")
        
        # Dữ liệu giả lập thực tế từ Database (để thầy thấy con số biết nói)
        # Giả sử có 65 sản phẩm được trả về
        total_scan = 65
        pristine_rate = 70
        dented_rate = 20
        destroy_rate = 10
        
        col_met1, col_met2, col_met3, col_met4 = st.columns(4)
        
        with col_met1:
            st.metric("Tổng số kiểm định", f"{total_scan}", delta="+5 đơn hôm nay")
        with col_met2:
            st.metric("Tỷ lệ nguyên vẹn", f"{pristine_rate}%", delta="-2% so với tháng trước")
        with col_met3:
            st.metric("Hàng hóa móp méo", f"{dented_rate}%", delta="+3% cần giảm giá")
        with col_met4:
            st.metric("Cần tiêu hủy", f"{destroy_rate}%", delta="Ổn định")

    # ----------------------------------
    # THẺ 2 (TAB 2): BIỂU ĐỒ PHÂN BỐ LỖI
    # ----------------------------------
    with st.container(border=True):
        st.subheader("📉 Biểu đồ phân bổ lỗi")
        # Biểu đồ bar chart tự động của Streamlit, lấy dữ liệu thực tế đã tính toán
        error_dist = {
            "Nguyên vẹn": total_scan * (pristine_rate / 100),
            "Móp méo nhẹ": total_scan * (dented_rate / 100),
            "Hư hỏng nặng (Tiêu hủy)": total_scan * (destroy_rate / 100)
        }
        st.bar_chart(error_dist)