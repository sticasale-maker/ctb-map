import numpy as np,cv2
W=np.load('ecc.npy')[:2]; Winv=cv2.invertAffineTransform(W); x0,y0=720,480
def disp2A(x,y):            # 2.jpg display frame (2494 wide) -> NSW z20 mosaic pixels
    gx,gy=x*2000/2494,y*2000/2494; wx,wy=0.71*gx+560,0.71*gy+67
    q=Winv@np.array([wx-x0,wy-y0,1.0]); return (float(q[0]+x0),float(q[1]+y0))
