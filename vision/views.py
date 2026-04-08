import cv2
import numpy as np
import base64
from django.shortcuts import render
from django.http import JsonResponse
from rembg import remove

def vision_home(request):
    return render(request, 'vision/index.html')

# ==========================================
# 1. AI BACKGROUND REMOVAL
# ==========================================
def remove_bg(request):
    if request.method == 'POST' and request.FILES.get('image'):
        try:
            image_file = request.FILES['image']
            input_image_bytes = image_file.read()

            # Pass the raw image bytes to the rembg neural network
            output_image_bytes = remove(input_image_bytes)

            # Convert the transparent PNG bytes to Base64
            img_base64 = base64.b64encode(output_image_bytes).decode('utf-8')
            image_data_url = f"data:image/png;base64,{img_base64}"

            return JsonResponse({'success': True, 'image': image_data_url})
            
        except Exception as e:
            return JsonResponse({'success': False, 'error': str(e)})

    return JsonResponse({'success': False, 'error': 'Invalid request'})

# ==========================================
# 2. SMART FACE CENSOR (ANONYMIZER)
# ==========================================
def censor_face(request):
    if request.method == 'POST' and request.FILES.get('image'):
        try:
            image_file = request.FILES['image']
            image_bytes = image_file.read()
            np_arr = np.frombuffer(image_bytes, np.uint8)
            img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

            # Load OpenCV's pre-trained face detection model (Haar Cascade)
            face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

            # Convert to grayscale for faster processing
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # Detect faces in the image
            # scaleFactor=1.1, minNeighbors=5 are standard reliable parameters
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

            # Loop through all detected faces
            for (x, y, w, h) in faces:
                # 1. Extract the Region of Interest (the face itself)
                face_roi = img[y:y+h, x:x+w]
                
                # 2. Apply a massive Gaussian Blur to that specific area
                blurred_face = cv2.GaussianBlur(face_roi, (99, 99), 30)
                
                # 3. Paste the blurred face back onto the original image matrix
                img[y:y+h, x:x+w] = blurred_face

            # Encode and send back
            _, buffer = cv2.imencode('.jpg', img)
            img_base64 = base64.b64encode(buffer).decode('utf-8')
            image_data_url = f"data:image/jpeg;base64,{img_base64}"

            return JsonResponse({'success': True, 'image': image_data_url})
            
        except Exception as e:
            return JsonResponse({'success': False, 'error': str(e)})

    return JsonResponse({'success': False, 'error': 'Invalid request'})