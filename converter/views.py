import os
from django.shortcuts import render
from django.core.files.storage import FileSystemStorage
from django.conf import settings
from PIL import Image

def index(request):
    context = {}
    if request.method == 'POST' and request.FILES.get('image'):
        # 1. Get uploaded file and user inputs
        upload = request.FILES['image']
        target_format = request.POST.get('format', 'JPEG').upper()
        # Default quality to 90 if not provided
        quality = int(request.POST.get('quality', 90)) 

        # 2. Save the original uploaded file temporarily
        fss = FileSystemStorage()
        original_filename = fss.save(upload.name, upload)
        original_filepath = os.path.join(settings.MEDIA_ROOT, original_filename)

        # 3. Process the image using Pillow
        try:
            with Image.open(original_filepath) as img:
                # Handle transparency issues (e.g., PNG to JPG)
                if img.mode in ("RGBA", "P") and target_format in ("JPEG", "BMP"):
                    img = img.convert("RGB")

                # 4. Define the new filename and path
                base_name = os.path.splitext(original_filename)[0]
                new_filename = f"{base_name}_converted.{target_format.lower()}"
                new_filepath = os.path.join(settings.MEDIA_ROOT, new_filename)

                # 5. Save the converted/compressed image
                # PDF saving requires special handling in Pillow
                if target_format == 'PDF':
                    img.save(new_filepath, format='PDF', resolution=100.0)
                else:
                    img.save(new_filepath, format=target_format, quality=quality)

                # 6. Pass the download URL to the template
                context['download_url'] = f"{settings.MEDIA_URL}{new_filename}"
                context['success'] = True

        except Exception as e:
            context['error'] = f"An error occurred: {str(e)}"

    return render(request, 'converter/index.html', context)