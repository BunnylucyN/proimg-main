# main.py
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import Response, JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import numpy as np
import cv2
import os, tempfile

from typing import List

app = FastAPI()


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


app.mount("/static", StaticFiles(directory="."), name="static")

@app.get("/")
def home():
    return FileResponse("index.html")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/stitch")
async def stitch(
    files: List[UploadFile] = File(..., description="เลือกรูป >= 2"),
    mode: str = Form("panorama"),    
    max_width: int = Form(2000),     
):
    if len(files) < 2:
        return JSONResponse({"error": "ต้องมีภาพอย่างน้อย 2 รูป"}, status_code=400)

    images = []
    for f in files:
        raw = await f.read()
        arr = np.frombuffer(raw, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return JSONResponse({"error": f"อ่านไฟล์ไม่ได้: {f.filename}"}, status_code=400)
        if max_width and img.shape[1] > max_width:
            scale = max_width / float(img.shape[1])
            img = cv2.resize(img, (int(img.shape[1]*scale), int(img.shape[0]*scale)), interpolation=cv2.INTER_AREA)
        images.append(img)

    stitch_mode = cv2.Stitcher_SCANS if mode.lower() == "scans" else cv2.Stitcher_PANORAMA
    stitcher = cv2.Stitcher_create(stitch_mode)
    status, pano = stitcher.stitch(images)

    if status != cv2.Stitcher_OK or pano is None:
        return JSONResponse({
            "error": f"stitch ล้มเหลว (status={status})",
            "hints": [
                "เพิ่ม overlap 30–60%",
                "หลีกเลี่ยงภาพเบลอ/แสงต่างกันมาก",
                "ลองสลับโหมด panorama/scans",
                "ตั้ง max_width=0 เพื่อไม่ย่อรูป"
            ]
        }, status_code=422)

   
    pad = cv2.copyMakeBorder(pano, 10,10,10,10, cv2.BORDER_CONSTANT, value=(0,0,0))
    gray = cv2.cvtColor(pad, cv2.COLOR_BGR2GRAY)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY)
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        x, y, w, h = cv2.boundingRect(max(cnts, key=cv2.contourArea))
        pad = pad[y:y+h, x:x+w]

    ok, out = cv2.imencode(".jpg", pad, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        return JSONResponse({"error": "บันทึกภาพล้มเหลว"}, status_code=500)

    return Response(content=out.tobytes(), media_type="image/jpeg")
# --- เพิ่มด้านล่างไฟล์ main.py ---

def _auto_crop_black_border(bgr_img):
    """Crop ขอบดำแบบเดียวกับใน /stitch"""
    pad = cv2.copyMakeBorder(bgr_img, 10,10,10,10, cv2.BORDER_CONSTANT, value=(0,0,0))
    gray = cv2.cvtColor(pad, cv2.COLOR_BGR2GRAY)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY)
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        x, y, w, h = cv2.boundingRect(max(cnts, key=cv2.contourArea))
        pad = pad[y:y+h, x:x+w]
    return pad

def _letterbox_to_2to1(bgr_img):
    """
    บังคับอัตราส่วน 2:1 แบบไม่บิดภาพ: ใช้การ pad/crop เล็กน้อย
    - ถ้าสูงเกิน -> crop กลาง
    - ถ้าสูงน้อย -> pad บน/ล่าง
    """
    H, W = bgr_img.shape[:2]
    target_H = W // 2  # 2:1 (W : H)
    if H == target_H:
        return bgr_img.copy()

    if H > target_H:
        # crop กลางตามแนวตั้ง
        y0 = max(0, (H - target_H)//2)
        y1 = y0 + target_H
        return bgr_img[y0:y1, :]
    else:
        # pad บน/ล่าง
        pad_total = target_H - H
        top = pad_total // 2
        bottom = pad_total - top
        return cv2.copyMakeBorder(bgr_img, top, bottom, 0, 0,
                                  cv2.BORDER_CONSTANT, value=(0,0,0))

def _read_video_frames(tmp_path, frame_step=10, max_frames=20, max_width=1280):
    """
    อ่านเฟรมจากวิดีโอแบบสุ่มตัวอย่าง
    - frame_step: ข้ามกี่เฟรมต่อการเก็บ 1 เฟรม (ช่วยคุม overlap)
    - max_frames: เก็บสูงสุดกี่เฟรม (กันโอเวอร์เมมโมรี่/เวลานาน)
    - max_width: ถ้ากว้างเกินจะย่อเพื่อให้ stitch เร็วขึ้น
    """
    cap = cv2.VideoCapture(tmp_path)
    if not cap.isOpened():
        return [], "เปิดวิดีโอไม่ได้"

    frames = []
    idx = 0
    grabbed = True
    while grabbed and len(frames) < max_frames:
        grabbed, frame = cap.read()
        if not grabbed:
            break
        if idx % frame_step == 0:
            if frame is None:
                break
            # BGR image
            h, w = frame.shape[:2]
            if max_width and w > max_width:
                scale = max_width / float(w)
                frame = cv2.resize(frame, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_AREA)
            frames.append(frame)
        idx += 1

    cap.release()
    if len(frames) < 2:
        return [], "ต้องได้เฟรมอย่างน้อย 2 เฟรม"
    return frames, None

@app.post("/stitch_video")
async def stitch_video(
    video: UploadFile = File(..., description="อัปโหลดไฟล์วิดีโอ"),
    mode: str = Form("panorama"),           # panorama / scans
    frame_step: int = Form(10),             # ทุก ๆ กี่เฟรมจึงจะเก็บ 1 เฟรม
    max_frames: int = Form(20),             # จำกัดจำนวนเฟรมที่นำไป stitch
    max_width: int = Form(1280),            # ย่อความกว้างของเฟรม
    force_equirect_2to1: int = Form(1),     # 1=ปรับเป็น 2:1 ด้วย letterbox/crop
):
    try:
        raw = await video.read()
    except Exception:
        return JSONResponse({"error": "อ่านไฟล์วิดีโอล้มเหลว"}, status_code=400)

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(video.filename or '')[-1]) as tmp:
            tmp.write(raw)
            tmp_path = tmp.name
    except Exception:
        return JSONResponse({"error": "ไม่สามารถเซฟไฟล์ชั่วคราวได้"}, status_code=500)

    try:
        # 2) อ่านเฟรม
        frames, err = _read_video_frames(tmp_path, frame_step=frame_step, max_frames=max_frames, max_width=max_width)
        if err:
            return JSONResponse({
                "error": f"extract เฟรมล้มเหลว: {err}",
                "hints": [
                    "ตรวจสอบวิดีโอว่าเปิดได้",
                    "เพิ่ม max_frames หรือ ลด frame_step",
                    "ตั้ง max_width=0 ถ้าต้องการความละเอียดสูง"
                ]}, status_code=422)

        # 3) stitch
        stitch_mode = cv2.Stitcher_SCANS if mode.lower() == "scans" else cv2.Stitcher_PANORAMA
        stitcher = cv2.Stitcher_create(stitch_mode)
        status, pano = stitcher.stitch(frames)

        if status != cv2.Stitcher_OK or pano is None:
            return JSONResponse({
                "error": f"stitch ล้มเหลว (status={status})",
                "hints": [
                    "หมุนกล้องให้ overlap 30–60%",
                    "เลี่ยงเบลอ/แสงต่างกันมาก",
                    "ลองโหมด panorama/scans",
                    "เพิ่ม max_frames หรือ ลด frame_step"
                ]}, status_code=422)

        pano = _auto_crop_black_border(pano)

        if force_equirect_2to1:
            pano = _letterbox_to_2to1(pano)

        ok, out = cv2.imencode(".jpg", pano, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        if not ok:
            return JSONResponse({"error": "บันทึกรูปล้มเหลว"}, status_code=500)

        return Response(content=out.tobytes(), media_type="image/jpeg")

    finally:

        try:
            os.remove(tmp_path)
        except Exception:
            pass
