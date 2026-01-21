import cv2
import mediapipe as mp
import numpy as np
import time
import json
import os
from datetime import datetime

# --- 설정 ---
LOG_DIR = "evidence"
if not os.path.exists(LOG_DIR):
    os.makedirs(LOG_DIR)

class MultiModeCoach:
    def __init__(self):
        # MediaPipe FaceMesh 초기화
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # 상태 관리 변수
        # IDLE(대기) -> BASELINE(전) -> GUIDING(후/가이드) -> RESULT(결과)
        self.state = 'IDLE'
        self.current_mode = 'A' # 초기 모드: A (Smile)
        self.start_time = 0
        self.baseline_data = []
        self.after_data = []
        self.log_result = {}
        
        # 모드별 설정 (화면 표시 텍스트 및 목표 지표)
        self.mode_config = {
            'A': {'title': "Mode A: Smile Guide", 'target': 'smile_score', 'desc': "Smile Bigger!", 'unit': ''},
            'B': {'title': "Mode B: Angle Guide", 'target': 'roll_deg', 'desc': "Keep Head Straight", 'unit': 'deg'},
            'C': {'title': "Mode C: Symmetry Guide", 'target': 'asym_percent', 'desc': "Balance Lips", 'unit': '%'}
        }

    def calculate_metrics(self, landmarks, img_w, img_h):
        # 1. Roll Angle (고개 기울기)
        left_eye = landmarks[33]
        right_eye = landmarks[263]
        dx = (right_eye.x - left_eye.x) * img_w
        dy = (right_eye.y - left_eye.y) * img_h
        roll_deg = np.degrees(np.arctan2(dy, dx))

        # 2. Asymmetry (입꼬리 비대칭 %)
        left_mouth = landmarks[61]
        right_mouth = landmarks[291]
        diff_y = abs(left_mouth.y - right_mouth.y) * img_h
        face_width = abs(landmarks[454].x - landmarks[234].x) * img_w
        asym_percent = (diff_y / face_width) * 100

        # 3. Smile Score (입꼬리 길이 / 얼굴 너비) -> 정규화된 미소 강도
        mouth_width = np.sqrt((left_mouth.x - right_mouth.x)**2 + (left_mouth.y - right_mouth.y)**2) * img_w
        smile_score = (mouth_width / face_width) * 3.0 # 스케일 보정
        
        return {
            'roll_deg': roll_deg,
            'asym_percent': asym_percent,
            'smile_score': smile_score
        }

    def save_log(self, mode, baseline_avg, after_avg):
        target_key = self.mode_config[mode]['target']
        
        # 변화량 계산
        delta = after_avg - baseline_avg
        
        # 개선 여부 판단 로직 (모드별 성공 기준이 다름)
        improved = False
        if mode == 'A' and delta > 0.1: improved = True # 미소는 커져야 함
        elif mode == 'B' and abs(after_avg) < abs(baseline_avg): improved = True # 각도는 0에 가까워야 함
        elif mode == 'C' and after_avg < baseline_avg: improved = True # 비대칭은 작아야 함

        log_data = {
            "timestamp": datetime.now().isoformat(),
            "mode": mode,
            "metric": target_key,
            "baseline": round(baseline_avg, 2),
            "after": round(after_avg, 2),
            "delta": round(delta, 2),
            "result": "SUCCESS" if improved else "KEEP_TRYING"
        }
        
        # JSON 파일에 추가 (Append 모드)
        with open(f"{LOG_DIR}/multi_mode_log.json", "a") as f:
            f.write(json.dumps(log_data) + "\n")
        
        print(f"[LOG SAVED] {log_data}")
        return log_data

    def run(self):
        # 카메라 0번 열기
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("❌ 카메라를 찾을 수 없습니다.")
            return

        print("--- Smart Mirror Coach Started ---")
        print("[1] Smile Mode  [2] Angle Mode  [3] Symmetry Mode")
        print("[SPACE] Start Measurement  [q] Quit")

        while cap.isOpened():
            success, image = cap.read()
            if not success: continue

            # 거울 모드 (좌우 반전)
            image = cv2.flip(image, 1)
            h, w, _ = image.shape
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results = self.face_mesh.process(rgb_image)
            
            # 현재 모드 설정 가져오기
            config = self.mode_config[self.current_mode]
            unit = config['unit']
            
            # 상단 제목 표시
            cv2.rectangle(image, (0, 0), (w, 60), (30, 30, 30), -1)
            cv2.putText(image, config['title'], (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            
            current_val = 0.0

            if results.multi_face_landmarks:
                metrics = self.calculate_metrics(results.multi_face_landmarks[0].landmark, w, h)
                current_val = metrics[config['target']]

                # --- 상태 머신 (State Machine) ---
                if self.state == 'IDLE':
                    guide_msg = "Press [SPACE] to Start"
                    guide_color = (200, 200, 200)
                    cv2.putText(image, f"Current: {current_val:.2f} {unit}", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

                elif self.state == 'BASELINE':
                    elapsed = time.time() - self.start_time
                    remain = 3 - int(elapsed)
                    guide_msg = f"Measuring Baseline... {remain}"
                    guide_color = (0, 0, 255) # 빨강
                    
                    self.baseline_data.append(current_val)
                    
                    if elapsed > 3.0:
                        self.baseline_avg = sum(self.baseline_data) / len(self.baseline_data)
                        self.state = 'GUIDING'
                        self.start_time = time.time() # 시간 리셋

                elif self.state == 'GUIDING':
                    elapsed = time.time() - self.start_time
                    remain = 3 - int(elapsed)
                    guide_msg = f"{config['desc']} ({remain}s)"
                    guide_color = (0, 255, 255) # 노랑
                    
                    self.after_data.append(current_val)
                    
                    # 시각적 가이드 (중앙 타원)
                    cv2.ellipse(image, (w//2, h//2), (150, 200), 0, 0, 360, guide_color, 4)
                    
                    if elapsed > 3.0:
                        self.after_avg = sum(self.after_data) / len(self.after_data)
                        self.log_result = self.save_log(self.current_mode, self.baseline_avg, self.after_avg)
                        self.state = 'RESULT'

                elif self.state == 'RESULT':
                    guide_color = (0, 255, 0)
                    guide_msg = f"Result: {self.log_result['result']}"
                    
                    # 결과 상세 박스
                    cv2.rectangle(image, (w//2 - 150, h//2 - 60), (w//2 + 150, h//2 + 60), (0, 0, 0), -1)
                    cv2.putText(image, f"Before: {self.log_result['baseline']:.2f}", (w//2 - 130, h//2 - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                    cv2.putText(image, f"After:  {self.log_result['after']:.2f}", (w//2 - 130, h//2 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, guide_color, 2)
                    
                    cv2.putText(image, "Press [SPACE] to Retry", (w//2 - 140, h - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)

                # 중앙 메시지 출력
                if self.state != 'RESULT':
                    cv2.putText(image, guide_msg, (w//2 - 150, h - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, guide_color, 2)

            else:
                cv2.putText(image, "No Face Detected", (w//2 - 100, h//2), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            cv2.imshow('Smart Mirror Coach - MultiMode', image)

            # 키 입력 처리
            key = cv2.waitKey(5) & 0xFF
            if key == ord('q'):
                break
            elif key == ord(' '): # 스페이스바: 시작 / 재시작
                if self.state == 'IDLE' or self.state == 'RESULT':
                    self.state = 'BASELINE'
                    self.start_time = time.time()
                    self.baseline_data = []
                    self.after_data = []
            elif key == ord('1'): # 모드 변경
                self.current_mode = 'A'
                self.state = 'IDLE'
            elif key == ord('2'):
                self.current_mode = 'B'
                self.state = 'IDLE'
            elif key == ord('3'):
                self.current_mode = 'C'
                self.state = 'IDLE'

        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    app = MultiModeCoach()
    app.run()