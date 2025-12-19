import secretflow as sf
from Crypto.PublicKey import RSA
from Crypto.Cipher import PKCS1_v1_5
import base64
import random

# 初始化SecretFlow环境，创建两方参与
sf.init(parties=['Alice', 'Bob'], address='local')
alice = sf.PYU('Alice')
bob = sf.PYU('Bob')


# Alice方生成RSA密钥对
def generate_rsa_keypair():
    """在Alice方生成RSA公私钥对"""
    from Crypto.PublicKey import RSA
    key = RSA.generate(2048)
    private_key = key.exportKey(format='PEM')
    public_key = key.publickey().exportKey(format='PEM')
    return public_key, private_key


# Bob方使用公钥加密消息
def encrypt_message(public_key_pem, message):
    """在Bob方使用公钥加密消息"""
    from Crypto.PublicKey import RSA
    from Crypto.Cipher import PKCS1_v1_5
    import base64

    rsa_key = RSA.importKey(public_key_pem)
    cipher = PKCS1_v1_5.new(rsa_key)

    # 对消息进行加密
    cipher_text = cipher.encrypt(message.encode('utf-8'))

    # 使用base64编码以便安全传输
    encrypted_message = base64.b64encode(cipher_text).decode('utf-8')
    return encrypted_message


# Alice方使用私钥解密消息
def decrypt_message(private_key_pem, encrypted_message):
    """在Alice方使用私钥解密消息"""
    from Crypto.PublicKey import RSA
    from Crypto.Cipher import PKCS1_v1_5
    import base64

    rsa_key = RSA.importKey(private_key_pem)
    cipher = PKCS1_v1_5.new(rsa_key)

    # 解码base64并解密
    cipher_text = base64.b64decode(encrypted_message.encode('utf-8'))
    decrypted_message = cipher.decrypt(cipher_text, None)

    if decrypted_message is None:
        raise ValueError("解密失败")

    return decrypted_message.decode('utf-8')


def main():
    print("1.Alice正在生成RSA密钥对...")
    key_pair = alice(generate_rsa_keypair)()
    public_key, private_key = sf.reveal(key_pair)

    print("RSA密钥对生成完成!")
    print(f"公钥长度: {len(public_key)} 字节")
    print(f"私钥长度: {len(private_key)} 字节")

    # 将公钥安全传输给Bob
    print("2.Alice将公钥安全传输给Bob...")
    a_public_key = alice(lambda :public_key)()
    b_public_key = a_public_key.to(bob)


    # 步骤2: Bob使用公钥加密消息
    original_message = "Hello SecretFlow!"
    print(f"3.Bob使用公钥加密消息: '{original_message}'")
    print(sf.reveal(b_public_key))
    # 在Bob方执行加密
    encrypted_msg_obj = bob(encrypt_message)(b_public_key, original_message)
    encrypted_message = sf.reveal(encrypted_msg_obj)

    print("消息加密完成!")
    print(f"加密后的消息 (Base64): {encrypted_message[:100]}...")

    # 步骤3: Alice使用私钥解密消息
    print("4. Alice使用私钥解密消息...")
    a_encrypted_message = bob(lambda : encrypted_message)().to(alice)

    # 在Alice方执行解密
    decrypted_msg_obj = alice(decrypt_message)(private_key, a_encrypted_message)
    decrypted_message = sf.reveal(decrypted_msg_obj)

    print("消息解密完成!")
    print(f"解密后的消息: '{decrypted_message}'")

    # 验证加解密是否正确
    if decrypted_message == original_message:
        print("加解密验证成功! ")
    else:
        print("加解密验证失败!")

    print("=== 演示结束 ===")


if __name__ == '__main__':
    main()