import cv2,numpy as np,json
G=cv2.imread('g49_lbox.png').astype(np.float32)
G=cv2.bilateralFilter(G,9,30,5)
b,g,r=G[...,0],G[...,1],G[...,2]
V=G.max(2); mn=G.min(2); S=(V-mn)/np.maximum(V,1)
lum=0.3*r+0.59*g+0.11*b
reef=(lum<95)
L0=cv2.cvtColor(cv2.imread('g49_lbox.png'),cv2.COLOR_BGR2GRAY).astype(np.float32)
mu=cv2.blur(L0,(9,9)); sd=np.sqrt(np.maximum(cv2.blur(L0*L0,(9,9))-mu*mu,0))
rock=(~reef)&(S<0.35)&(r>b*0.85)&(sd>14)          # grey/brown exposed rock: not cyan, and textured (shallow sand is smooth)
foam=(S<0.18)&(lum>190)
C=np.zeros(V.shape,np.uint8)                       # 0 sand, 1 reef, 2 rock
C[reef]=1; C[rock&~foam]=2
C=cv2.medianBlur(C,7)
np.save('loop_cls.npy',C)
vis=np.zeros(G.shape,np.uint8); vis[C==0]=(170,210,225); vis[C==1]=(60,70,30); vis[C==2]=(110,120,135)
W,E,N,S_,w,h=[float(v) for v in open('lbox.txt').read().split()]
L=json.load(open('loop_ll.json')); p=np.array([[(a-W)/(E-W)*w,(N-bb)/(N-S_)*h] for a,bb in L],np.int32)
cv2.polylines(vis,[p],True,(0,0,255),2)
cv2.imwrite('loop_cls.jpg',np.hstack([vis,cv2.imread('g49_lbox_loop.jpg')]))
