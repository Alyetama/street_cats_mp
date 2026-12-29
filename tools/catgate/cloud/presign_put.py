"""Write upload-only links (S3 SigV4 presigned PUT) for a fixed list of
result files. Reads the remote's settings from `rclone config dump` on
stdin; prints nothing secret. Output: name<TAB>local path<TAB>url."""
import datetime, hashlib, hmac, json, sys, urllib.parse

remote, bucket_prefix, out, expires = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
cfg = json.load(sys.stdin)[remote]
ak, sk = cfg['access_key_id'], cfg['secret_access_key']
host = cfg['endpoint'].replace('https://', '').strip('/')
region = cfg.get('region') or 'us-east-1'
bucket, _, prefix = bucket_prefix.partition('/')


def sign(key, msg):
    return hmac.new(key, msg.encode(), hashlib.sha256).digest()


def presign(method, key):
    now = datetime.datetime.now(datetime.timezone.utc)
    amz, day = now.strftime('%Y%m%dT%H%M%SZ'), now.strftime('%Y%m%d')
    scope = '%s/%s/s3/aws4_request' % (day, region)
    path = '/' + urllib.parse.quote('%s/%s' % (bucket, key))
    q = {'X-Amz-Algorithm': 'AWS4-HMAC-SHA256',
         'X-Amz-Credential': '%s/%s' % (ak, scope), 'X-Amz-Date': amz,
         'X-Amz-Expires': str(expires), 'X-Amz-SignedHeaders': 'host'}
    cq = '&'.join('%s=%s' % (urllib.parse.quote(k, safe=''),
                             urllib.parse.quote(v, safe=''))
                  for k, v in sorted(q.items()))
    creq = '\n'.join([method, path, cq, 'host:%s\n' % host, 'host',
                      'UNSIGNED-PAYLOAD'])
    sts = '\n'.join(['AWS4-HMAC-SHA256', amz, scope,
                     hashlib.sha256(creq.encode()).hexdigest()])
    k = sign(sign(sign(sign(('AWS4' + sk).encode(), day), region), 's3'),
             'aws4_request')
    sig = hmac.new(k, sts.encode(), hashlib.sha256).hexdigest()
    return 'https://%s%s?%s&X-Amz-Signature=%s' % (host, path, cq, sig)


n = 0
with open(out, 'w') as f:
    for line in sys.stdin if False else open(sys.argv[5]):
        name, local, key = line.rstrip('\n').split('\t')
        f.write('%s\t%s\t%s\n' % (name, local, presign('PUT', prefix + '/' + key)))
        n += 1
print('wrote %d upload links, valid %.1f days' % (n, expires / 86400))
