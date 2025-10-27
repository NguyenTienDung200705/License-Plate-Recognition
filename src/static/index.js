// ---------------------- DOM ELEMENTS ----------------------
const fileInput = document.getElementById("fileInput");
const dropZone = document.getElementById("dropZone");
const previewImage = document.getElementById("previewImage");
const videoPreview = document.getElementById("videoPreview");
const captureCanvas = document.getElementById("captureCanvas");
const emptyNotice = document.getElementById("emptyNotice");
const annotatedImg = document.getElementById("annotatedImg");
const plateText = document.getElementById("plateText");
const plateConf = document.getElementById("plateConf");
const statusMeta = document.getElementById("statusMeta");
const appStatus = document.getElementById("appStatus");

// Nếu có element rawJson, uncomment hoặc xóa các dòng dùng rawJson
// const rawJson = document.getElementById("rawJson");

let currentDataUrl = null;
let stream = null;
const PREDICT_URL = "/predict"; // route nhận ảnh
const PREDICT_VIDEO_URL = "/predict_video"; // route nhận video

// ==========================================================
// GỬI ẢNH LÊN SERVER FLASK
// ==========================================================
async function sendToServer(dataUrl) {
  if (!dataUrl) return;
  const base64 = dataUrl.split(",")[1];
  if (!base64) return;

  statusMeta.textContent = "Đang gửi...";
  appStatus.textContent = "Processing...";

  try {
    const res = await fetch(PREDICT_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image: base64 })
    });

    const js = await res.json();

    if (!res.ok || js.error) {
      statusMeta.textContent = "Lỗi";
      appStatus.textContent = "Error";
      alert("Server báo lỗi: " + (js.error || res.statusText));
      return;
    }

    const plate = js.plate || "--";
    const conf = js.confidence || 0;
    const ann = js.annotated || null;

    plateText.textContent = plate;
    plateConf.textContent = "Confidence: " + (typeof conf === "number" ? conf.toFixed(3) : conf);
    appStatus.textContent = "Ready";

    if (ann) {
      annotatedImg.src = "data:image/jpeg;base64," + ann;
      annotatedImg.style.display = "block";
    } else {
      annotatedImg.style.display = "none";
    }
    // Hiển thị lại ảnh kết quả vào khu vực upload (bên trái)
    previewImage.src = "data:image/jpeg;base64," + ann;
    previewImage.style.display = "block";
    videoPreview.style.display = "none";
    emptyNotice.style.display = "none";


  } catch (err) {
    statusMeta.textContent = "Lỗi";
    appStatus.textContent = "Error";
    alert("Không gửi được yêu cầu: " + err.message);
  }
}

// ==========================================================
// HIỂN THỊ ẢNH / VIDEO
// ==========================================================
function showPreviewImage(dataUrl) {
  videoPreview.style.display = "none";
  stopCameraStream();
  previewImage.src = dataUrl;
  previewImage.style.display = "block";
  emptyNotice.style.display = "none";
  currentDataUrl = dataUrl;
  sendToServer(dataUrl);
}

function showVideoPreview() {
  previewImage.style.display = "none";
  videoPreview.style.display = "block";
  document.getElementById("emptyNotice").style.display = "none";
  emptyNotice.style.display = "none";
  currentDataUrl = null;
}

// ==========================================================
// XỬ LÝ UPLOAD FILE (ẢNH + VIDEO)
// ==========================================================
fileInput.addEventListener("change", ev => {
  const file = ev.target.files[0];
  if (!file) return;
  
  // Hiện video preview ra giữa trong lúc chờ xử lý
  videoPreview.style.display = "block";
  videoPreview.src = URL.createObjectURL(file);
  previewImage.style.display = "none";
  annotatedImg.style.display = "none";
  emptyNotice.style.display = "none";

  dropZone.classList.add("uploading");
  if (file.type.startsWith("image/")) {
    const reader = new FileReader();
    reader.onload = e => showPreviewImage(e.target.result);
    reader.readAsDataURL(file);
  } else if (file.type.startsWith("video/")) {
    sendVideoToServer(file);
  } else {
    alert("Vui lòng chọn file hợp lệ (ảnh hoặc video).");
  }
});

// ==========================================================
// XỬ LÝ UPLOAD VIDEO
// ==========================================================
async function sendVideoToServer(file, speedFactor = 2) { // speedFactor >1 = chậm, <1 = nhanh
  if (!file) return;

  // Hiển thị video gốc bên trái và chạy song song
  const videoURL = URL.createObjectURL(file);
  videoPreview.src = videoURL;
  videoPreview.style.display = "block";
  videoPreview.play();

  const formData = new FormData();
  formData.append("file", file);

  appStatus.textContent = "Uploading video...";
  try {
    const res = await fetch("/predict_video", { method: "POST", body: formData });

    if (!res.ok) {
      alert("Upload thất bại: " + res.statusText);
      appStatus.textContent = "Error";
      return;
    }

    const data = await res.json();

    if (!data.results || data.results.length === 0) {
      appStatus.textContent = "No frames received";
      return;
    }

    appStatus.textContent = "Playing video...";
    let idx = 0;
    const startTime = performance.now();

    function showFrame() {
      if (idx >= data.results.length) {
        appStatus.textContent = "Done";
        return;
      }

      const item = data.results[idx];
      const elapsed = (performance.now() - startTime) / 1000; // thời gian thực
      const target = item.timestamp * speedFactor; // nhân với hệ số speed

      if (elapsed >= target) {
        if (item.frame) {
          annotatedImg.src = "data:image/jpeg;base64," + item.frame;
          annotatedImg.style.display = "block";
        }

        plateText.textContent = item.plate || "--";
        plateConf.textContent = `Confidence: ${item.confidence?.toFixed(2) || "0.00"} | Time: ${item.timestamp}s`;

        idx++;
      }

      requestAnimationFrame(showFrame);
    }

    showFrame();

  } catch (err) {
    console.error("Error uploading or processing video:", err);
    appStatus.textContent = "Error";
  }
}





// ==========================================================
// DRAG & DROP
// ==========================================================
dropZone.addEventListener("dragover", e => {
  e.preventDefault();
  dropZone.style.opacity = 0.8;
});
dropZone.addEventListener("dragleave", e => {
  e.preventDefault();
  dropZone.style.opacity = 1;
});
dropZone.addEventListener("drop", e => {
  e.preventDefault();
  dropZone.style.opacity = 1;

  const file = e.dataTransfer.files[0];
  if (!file) return;

  if (file.type.startsWith("image/")) {
    const reader = new FileReader();
    reader.onload = ev => showPreviewImage(ev.target.result);
    reader.readAsDataURL(file);
  } else if (file.type.startsWith("video/")) {
    sendVideoToServer(file);
  } else {
    alert("Vui lòng chọn tệp hợp lệ.");
  }
});

// ==========================================================
// CAMERA
// ==========================================================
let isCameraRunning = false; // 🔹 Biến kiểm soát trạng thái camera

document.getElementById("btnCamera").addEventListener("click", async () => {
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: 1280, height: 720 },
      audio: false
    });
    videoPreview.srcObject = stream;
    videoPreview.play();
    showVideoPreview();
    appStatus.textContent = "Camera đang bật...";
    isCameraRunning = true; // ✅ Bật trạng thái camera
    startFrameSending(); // ⬅️ Gửi frame sang Flask
  } catch (err) {
    alert("Không thể mở camera: " + err.message);
  }
});

document.getElementById("btnStop").addEventListener("click", () => stopCameraStream());

function stopCameraStream() {
  if (stream) {
    stream.getTracks().forEach(t => t.stop());
    stream = null;
    videoPreview.srcObject = null;
    appStatus.textContent = "📷 Camera đã dừng";
  }

  // 🔻 Reset trạng thái
  isCameraRunning = false;

  // 🧹 Xóa kết quả OCR
  annotatedImg.src = "";
  plateText.textContent = "";
  plateConf.textContent = "";
  annotatedImg.style.display = "none";
}

function startFrameSending() {
  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d");

  const sendFrame = async () => {
    if (!isCameraRunning) return; // 🚫 Ngừng gửi frame khi camera đã tắt

    // Đợi camera load kích thước thật
    if (!stream || !videoPreview.videoWidth || !videoPreview.videoHeight) {
      setTimeout(sendFrame, 500);
      return;
    }

    canvas.width = videoPreview.videoWidth;
    canvas.height = videoPreview.videoHeight;
    ctx.drawImage(videoPreview, 0, 0, canvas.width, canvas.height);

    const blob = await new Promise(resolve => canvas.toBlob(resolve, "image/jpeg"));
    const formData = new FormData();
    formData.append("frame", blob);

    try {
      const res = await fetch("/predict_frame", { method: "POST", body: formData });
      const data = await res.json();

      if (data.annotated) {
        annotatedImg.src = "data:image/jpeg;base64," + data.annotated;
        annotatedImg.style.display = "block";
      }

      if (data.plate) {
        plateText.textContent = data.plate;
        plateConf.textContent = `Confidence: ${data.confidence?.toFixed(2) || "0.00"}`;
      }

    } catch (err) {
      console.error("Lỗi gửi frame:", err);
    }

    // Gửi lại sau 500ms (2 fps)
    if (isCameraRunning) setTimeout(sendFrame, 500);
  };

  sendFrame();
}

// ==========================================================
// SNAPSHOT
// ==========================================================
document.getElementById("btnSnapshot").addEventListener("click", () => {
  const canvas = captureCanvas;
  let w = 640, h = 480;

  if (videoPreview.style.display !== "none") {
    w = videoPreview.videoWidth || 640;
    h = videoPreview.videoHeight || 480;
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(videoPreview, 0, 0, w, h);
    showPreviewImage(canvas.toDataURL("image/jpeg", 0.9));
  } else if (previewImage.style.display !== "none") {
    w = previewImage.naturalWidth || 640;
    h = previewImage.naturalHeight || 480;
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(previewImage, 0, 0, w, h);
    showPreviewImage(canvas.toDataURL("image/jpeg", 0.9));
  } else {
    alert("Không có nguồn để chụp.");
  }
});

// ==========================================================
// CÁC NÚT: COPY, SAVE, CLEAR, EXIT
// ==========================================================
document.getElementById("btnCopy").addEventListener("click", () => {
  const text = plateText.textContent || "";
  if (text && text !== "--")
    navigator.clipboard.writeText(text).then(() => alert("Đã copy: " + text));
});

document.getElementById("btnSave").addEventListener("click", () => {
  if (!annotatedImg.src) {
    alert("Chưa có ảnh kết quả để lưu.");
    return;
  }
  const a = document.createElement("a");
  a.href = annotatedImg.src;
  a.download = "annotated_plate.jpg";
  a.click();
});

document.getElementById("btnClear").addEventListener("click", () => {
  previewImage.src = "";
  previewImage.style.display = "none";
  videoPreview.src = "";
  videoPreview.style.display = "none";
  annotatedImg.src = "";
  annotatedImg.style.display = "none";
  plateText.textContent = "--";
  plateConf.textContent = "Confidence: -";
  // Nếu có rawJson, uncomment dòng này:
  // rawJson.value = "";
  emptyNotice.style.display = "block";
  currentDataUrl = null;
  stopCameraStream();

  dropZone.classList.remove("uploading");
  dropZone.style.opacity = "1";
});

document.getElementById("btnExit").addEventListener("click", () => {
  if (confirm("Thoát ứng dụng (đóng tab)?")) window.close();
});
window.addEventListener("load", () => {
  emptyNotice.style.display = "block";
});

