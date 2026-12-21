import hmac
import hashlib

def get_worker_api_token(
    message: str,
    secret: str,
):
    scope = 'generate_access_token'

    if isinstance(secret, str):
        secret = secret.encode()

    message = repr((scope, message))
    return hmac.new(
        secret,
        message.encode(),
        hashlib.sha256,
    ).hexdigest()

if __name__ == '__main__':
    worker_name: str = 'Colab Worker <tirtamoto@gmail.com>'
    worker_code: str = 'colab'
    secret: str = '278e3b1b-248b-4676-8f77-025c116dbe81'
    values = (worker_name, worker_code,)
    token_str = '|'.join(
        str(val) for val in values
    )
    print(get_worker_api_token(
        token_str,
        secret,
    ))