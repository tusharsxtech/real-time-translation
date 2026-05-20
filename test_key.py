# import os
# from dotenv import load_dotenv
# import urllib.request, json

# load_dotenv()
# key = os.getenv('ELEVENLABS_API_KEY', 'NOT FOUND')
# print(f'Key: {key[:12]}...')
# print(f'Length: {len(key)}')

# req = urllib.request.Request(
#     'https://api.elevenlabs.io/v1/user',
#     headers={'xi-api-key': key}
# )
# try:
#     res = urllib.request.urlopen(req)
#     print('Key VALID:', json.loads(res.read()))
# except Exception as e:
#     print('Key INVALID:', e)


import urllib.request, json
key = 'sk_688d20391b7b44f3165dac355422731392bdfc8e87d9e508'
print(f'Length: {len(key)}')
print(f'Starts with sk_: {key.startswith(chr(115)+chr(107)+chr(95))}')
req = urllib.request.Request('https://api.elevenlabs.io/v1/user', headers={'xi-api-key': key})
try:
    res = urllib.request.urlopen(req)
    print('VALID:', json.loads(res.read()))
except Exception as e:
    print('INVALID:', e)

import urllib.request, json

key = 'sk_688d20391b7b44f3165dac355422731392bdfc8e87d9e508'

# Test 1: basic auth
req = urllib.request.Request('https://api.elevenlabs.io/v1/user', headers={'xi-api-key': key})
try:
    res = urllib.request.urlopen(req)
    data = json.loads(res.read())
    print('Auth OK. Subscription:', data.get('subscription', {}).get('tier', 'unknown'))
except Exception as e:
    print('Auth failed:', e)

# Test 2: check STT models
req2 = urllib.request.Request('https://api.elevenlabs.io/v1/models', headers={'xi-api-key': key})
try:
    res2 = urllib.request.urlopen(req2)
    models = json.loads(res2.read())
    stt = [m for m in models if 'speech' in m.get('name','').lower() or 'scribe' in m.get('model_id','').lower()]
    print('STT models available:', [m.get('model_id') for m in stt])
except Exception as e:
    print('Models check failed:', e)