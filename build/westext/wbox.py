import numpy as np,json,cv2,math as m
KX,KY=92505.2,110574.0
W,E,N,S=151.29030,151.29215,-33.79905,-33.79985
w,h=int((E-W)*KX/0.1),int((N-S)*KY/0.1)
def nsw():
    J=json.load(open('nsw19.json')); n=2**J['z']*256; A=cv2.imread('nsw19.png')
    LON,LAT=np.meshgrid(W+(np.arange(w)+0.5)*(E-W)/w,N-(np.arange(h)+0.5)*(N-S)/h)
    gx=(LON+180)/360*n-J['X0']*256; gy=(1-np.arcsinh(np.tan(np.radians(LAT)))/np.pi)/2*n-J['Y0']*256
    return cv2.remap(A,gx.astype(np.float32),gy.astype(np.float32),cv2.INTER_CUBIC)
