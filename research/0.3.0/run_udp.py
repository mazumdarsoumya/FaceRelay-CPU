"""Local loopback experiment: real UDP sockets paced at capture time; an AF_PACKET tap counts IP bytes on the wire (lo)."""
import socket, struct, threading, time; from net import *
def run(r,red,seconds=20,port=47123):
    G,fps=r["G"],r["fps"]; P=r["pk"][:int(seconds*fps/G)]; rx=socket.socket(socket.AF_INET,socket.SOCK_DGRAM); rx.bind(("127.0.0.1",port)); rx.settimeout(1.5)
    tap=socket.socket(socket.AF_PACKET,socket.SOCK_RAW,socket.ntohs(3)); tap.bind(("lo",0)); tap.settimeout(1.5); ip=[];seen=set()
    def sniff():
        while True:
            try: f,addr=tap.recvfrom(4096)
            except socket.timeout: return
            if addr[2]==socket.PACKET_OUTGOING: continue
            h=f[14:]
            if len(h)>28 and h[9]==17 and struct.unpack("!H",h[22:24])[0]==port: ip.append(struct.unpack("!H",h[2:4])[0])
    got=[];lat=[]
    def recv():
        while True:
            try: d=rx.recv(4096)
            except socket.timeout: return
            got.append(d); lat.append(time.perf_counter()-sent[len(got)-1])
    sent=[]; th=[threading.Thread(target=f) for f in (sniff,recv)]; [t.start() for t in th]; tx=socket.socket(socket.AF_INET,socket.SOCK_DGRAM); t0=time.perf_counter()
    for k,p in enumerate(P):
        w=t0+k*G/fps-time.perf_counter(); 
        if w>0: time.sleep(w)
        sent.append(time.perf_counter()); tx.sendto(p,("127.0.0.1",port))
    [t.join() for t in th]; rx.close(); tap.close(); dur=len(P)*G/fps
    return dict(datagrams=len(P),received=len(got),identical=got==P,app_bytes=sum(map(len,P)),ip_bytes=sum(ip),captured=len(ip),duration_s=dur,app_kbps=sum(map(len,P))*8/dur/1000,ip_kbps=sum(ip)*8/dur/1000,median_loopback_us=float(np.median(lat)*1e6))
x,_,fps=session("grid","s13"); R=refstate("grid","s13"); o={"V2.2":run(enc1(x,fps),0),"FR":run(enc2(x,fps,R),0),"FR+R":run(enc2(x,fps,R,red=3),3)}
(ROOT/"results/udp.json").write_text(json.dumps(o,indent=1)); print(json.dumps(o))
