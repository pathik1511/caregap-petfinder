# First-photo embeddings with MobileNetV2 (ImageNet), the same network TF.js serves in the browser.
# Saves the 1280-d pooled embedding and the 1000 ImageNet class probabilities (breed classes included).
import os, numpy as np, tensorflow as tf
D='/root/work/img1'; files=sorted(os.listdir(D)); ids=[f.rsplit('-',1)[0] for f in files]
base=tf.keras.applications.MobileNetV2(weights='imagenet',include_top=True)
emb_layer=base.get_layer('global_average_pooling2d').output
m=tf.keras.Model(base.input,[emb_layer,base.output])
# Decode with PIL and resize with the same hand-written half-pixel bilinear as app/photo.js, so the browser reproduces
# these features exactly (TF's decode_jpeg differed from the browser's decoder; checked in src/parity_photo.js).
from PIL import Image
def bil(a,O=224):
    H,W,_=a.shape; a=a.astype(np.float64)
    iy=(np.arange(O)+0.5)*H/O-0.5; fy=np.floor(iy).astype(int); y0=np.clip(fy,0,H-1); y1=np.clip(fy+1,0,H-1); wy=(iy-fy)[:,None,None]
    ix=(np.arange(O)+0.5)*W/O-0.5; fx=np.floor(ix).astype(int); x0=np.clip(fx,0,W-1); x1=np.clip(fx+1,0,W-1); wx=(ix-fx)[None,:,None]
    top=a[y0][:,x0]+(a[y0][:,x1]-a[y0][:,x0])*wx; bot=a[y1][:,x0]+(a[y1][:,x1]-a[y1][:,x0])*wx
    return (top+(bot-top)*wy)/127.5-1
def batches(n=64):
    for i in range(0,len(files),n):
        yield np.stack([bil(np.asarray(Image.open(os.path.join(D,f)).convert('RGB'))) for f in files[i:i+n]]).astype(np.float32)
ds=batches()
E=[];P=[]
for i,b in enumerate(ds):
    e,p=m(b,training=False); E.append(e.numpy().astype(np.float16)); P.append(p.numpy().astype(np.float16))
    if i%40==0: print(i*64,flush=True)
np.savez_compressed('/root/work/derived/mnv2_img1.npz',ids=np.array(ids),emb=np.concatenate(E),prob=np.concatenate(P))
print('done',len(ids))
