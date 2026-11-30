"""
check_dinolite.py  —  Dino-Lite を OpenCV (DirectShow) で開けるか・取れる解像度・fps・制御可否を確認する

使い方: 付属ソフト（DinoCapture 等）を閉じてから
    python stereo/check_dinolite.py
見るところ:
  - "got" … 実際に設定された解像度（要求どおりになるか）
  - "measured" … 実測 fps
  - プロパティ値が -1 や 0 ばかりなら、OpenCV からは制御できない可能性が高い
最も大きい解像度で取れた1枚を dinolite_cam<番号>_<幅>x<高さ>.png として保存する（ピント・写り確認用）。
"""
import time
import cv2

RES = [(2592, 1944), (2560, 1920), (2048, 1536), (1920, 1080), (1280, 960), (640, 480)]
PROPS = [("auto_exposure", cv2.CAP_PROP_AUTO_EXPOSURE), ("exposure", cv2.CAP_PROP_EXPOSURE),
         ("autofocus", cv2.CAP_PROP_AUTOFOCUS), ("focus", cv2.CAP_PROP_FOCUS),
         ("gain", cv2.CAP_PROP_GAIN), ("zoom", cv2.CAP_PROP_ZOOM)]


def main():
    for idx in range(6):
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            continue
        ok, _ = cap.read()
        print(f"\n=== camera {idx}  open={ok} ===")
        if not ok:
            cap.release()
            continue
        best = None
        for w, h in RES:
            for fourcc in ("MJPG", "YUY2"):
                # 順序は rt_source.CameraSource と同じ（fps → 解像度 → FOURCC）
                cap.set(cv2.CAP_PROP_FPS, 30)
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
                aw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                ah = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                n, frame, t0 = 0, None, time.perf_counter()
                while time.perf_counter() - t0 < 1.5:
                    ok, f = cap.read()
                    if ok:
                        n += 1
                        frame = f
                fps = n / (time.perf_counter() - t0)
                print(f"req {w}x{h} {fourcc} -> got {aw}x{ah}, measured {fps:.1f} fps")
                if frame is not None and (best is None or frame.size > best.size):
                    best = frame
        for name, p in PROPS:
            print(f"  {name}: {cap.get(p)}")
        if best is not None:
            fn = f"dinolite_cam{idx}_{best.shape[1]}x{best.shape[0]}.png"
            cv2.imwrite(fn, best)
            print("  saved", fn)
        cap.release()


if __name__ == "__main__":
    main()
