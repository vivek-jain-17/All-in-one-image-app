import cv2
import numpy as np
import base64
from django.shortcuts import render
from django.http import JsonResponse

def editor_home(request):
    return render(request, 'editor/index.html')

def process_image(request):
    if request.method == 'POST' and request.FILES.get('image'):
        try:
            # 1. Get the image and ALL parameters from the frontend
            image_file = request.FILES['image']
            filter_type = request.POST.get('filter', 'none')
            brightness = int(request.POST.get('brightness', 0))
            contrast = int(request.POST.get('contrast', 0))
            saturation = int(request.POST.get('saturation', 0))
            warmth = int(request.POST.get('warmth', 0))

            # 2. Read image directly into OpenCV format (in-memory)
            image_bytes = image_file.read()
            np_arr = np.frombuffer(image_bytes, np.uint8)
            img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

            # ==========================================
            # 3. APPLY SLIDER ADJUSTMENTS (Core Matrix Math)
            # ==========================================
            
            if brightness != 0 or contrast != 0:
                alpha = float(contrast + 100) / 100
                beta = brightness
                img = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)

            if saturation != 0:
                hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
                hsv[:, :, 1] += saturation * 2.5 
                hsv[:, :, 1] = np.clip(hsv[:, :, 1], 0, 255)
                img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

            if warmth != 0:
                b, g, r = cv2.split(img.astype(np.float32))
                r += warmth
                b -= warmth
                img = cv2.merge((np.clip(b, 0, 255), np.clip(g, 0, 255), np.clip(r, 0, 255))).astype(np.uint8)

            # ==========================================
            # 4. APPLY ADVANCED ALGORITHMS & FILTERS
            # ==========================================
            
            if filter_type == 'grayscale':
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            elif filter_type == 'blur':
                img = cv2.GaussianBlur(img, (21, 21), 0)
            elif filter_type == 'edges':
                img = cv2.Canny(img, 100, 200)
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) # Keep 3 channels for histogram consistency
            elif filter_type == 'sepia':
                sepia_kernel = np.array([[0.272, 0.534, 0.393], [0.349, 0.686, 0.769], [0.393, 0.769, 0.189]])
                img = cv2.transform(img, sepia_kernel)
                img = np.clip(img, 0, 255).astype(np.uint8)
            elif filter_type == 'invert':
                img = cv2.bitwise_not(img)
            elif filter_type == 'sharpen':
                kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
                img = cv2.filter2D(img, -1, kernel)
            elif filter_type == 'emboss':
                kernel = np.array([[0, -1, -1], [1, 0, -1], [1, 1, 0]])
                img = cv2.filter2D(img, -1, kernel)
                img = cv2.add(img, 128)
            elif filter_type == 'pixelate':
                h, w = img.shape[:2]
                temp = cv2.resize(img, (w//15, h//15), interpolation=cv2.INTER_LINEAR)
                img = cv2.resize(temp, (w, h), interpolation=cv2.INTER_NEAREST)
            elif filter_type == 'sketch':
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                inv = cv2.bitwise_not(gray)
                blur = cv2.GaussianBlur(inv, (21, 21), 0)
                img = cv2.divide(gray, 255 - blur, scale=256)
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                
            elif filter_type == 'posterize':
                img = (img // 64) * 64
            elif filter_type == 'solarize':
                img = np.where(img < 128, img, 255 - img).astype(np.uint8)
            elif filter_type == 'motion_blur':
                kernel_size = 25
                kernel = np.zeros((kernel_size, kernel_size))
                kernel[int((kernel_size-1)/2), :] = np.ones(kernel_size)
                kernel /= kernel_size
                img = cv2.filter2D(img, -1, kernel)
            elif filter_type == 'cartoonify':
                img = cv2.stylization(img, sigma_s=60, sigma_r=0.07)
            elif filter_type == 'hdr':
                img = cv2.detailEnhance(img, sigma_s=12, sigma_r=0.15)
            elif filter_type == 'erosion':
                kernel = np.ones((5,5), np.uint8)
                img = cv2.erode(img, kernel, iterations=1)
            elif filter_type == 'dilation':
                kernel = np.ones((5,5), np.uint8)
                img = cv2.dilate(img, kernel, iterations=1)
            elif filter_type == 'binary_thresh':
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                _, img = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            elif filter_type == 'vignette':
                rows, cols = img.shape[:2]
                X_kernel = cv2.getGaussianKernel(cols, cols/2)
                Y_kernel = cv2.getGaussianKernel(rows, rows/2)
                kernel = Y_kernel * X_kernel.T
                mask = 255 * kernel / np.linalg.norm(kernel)
                for i in range(3):
                    img[:,:,i] = img[:,:,i] * mask
            elif filter_type == 'autumn_map':
                img = cv2.applyColorMap(img, cv2.COLORMAP_AUTUMN)
            elif filter_type == 'neon':
                edges = cv2.Canny(img, 100, 200)
                edges_3d = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
                img = cv2.applyColorMap(edges_3d, cv2.COLORMAP_HSV)

            # ==========================================
            # 5. CALCULATE RGB HISTOGRAM
            # ==========================================
            # Ensure image has 3 channels for calculation
            if len(img.shape) == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            
            hist_b = cv2.calcHist([img], [0], None, [256], [0, 256]).flatten().tolist()
            hist_g = cv2.calcHist([img], [1], None, [256], [0, 256]).flatten().tolist()
            hist_r = cv2.calcHist([img], [2], None, [256], [0, 256]).flatten().tolist()

            # 6. Encode the processed image
            _, buffer = cv2.imencode('.jpg', img)
            img_base64 = base64.b64encode(buffer).decode('utf-8')
            image_data_url = f"data:image/jpeg;base64,{img_base64}"

            return JsonResponse({
                'success': True, 
                'image': image_data_url,
                'hist': {'r': hist_r, 'g': hist_g, 'b': hist_b} # Send histogram data to JS
            })

        except Exception as e:
            return JsonResponse({'success': False, 'error': str(e)})

    return JsonResponse({'success': False, 'error': 'Invalid request'})