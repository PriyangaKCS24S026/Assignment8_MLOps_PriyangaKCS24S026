import base64

with open("/home/a01hw2483550/data/repo/MS/MLOps/assignment-08-PriyangaKCS24S026/IAM_Words/data/words/n02/n02-157/n02-157-08-03.png", "rb") as image_file: ##Replace the path with your image
    b64_string = base64.b64encode(image_file.read()).decode("utf-8")
    print(b64_string)
