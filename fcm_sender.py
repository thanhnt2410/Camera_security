import firebase_admin
from firebase_admin import credentials, messaging

cred = credentials.Certificate("serviceAccountKey.json")

if not firebase_admin._apps:
    firebase_admin.initialize_app(cred)

# token điện thoại nhận thông báo
DEVICE_TOKEN = "fNbHq5KQTgmflg60DAU3Lr:APA91bHOvYxMoDF8UMlLVfyH62xc98Ky6mKmvsETHjqncWKLFaMvu92kGcyRMYhKagTVd0yWKjXQ3QkmUq0Mq1DqyDJ2nWd1dURTvUDsw8Fpv41Eyl8g-kE"


def send_fcm(title, body):
    try:
        message = messaging.Message(
            notification=messaging.Notification(
                title=title,
                body=body
            ),
            token=DEVICE_TOKEN
        )

        response = messaging.send(message)
        print("[FCM] Sent:", response)

    except Exception as e:
        print("[FCM ERROR]", e)

if __name__ == "__main__":
    print("Sending test notification...")
    send_fcm(
        "🚨 Cảnh báo an ninh",
        "Phát hiện người lạ xâm nhập"
    )