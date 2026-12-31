/* The toy box. Fine sand as a height field in a float texture, photographs of real things on top of it, and one
   light that everything answers to: shadows are traced from each thing's own outline and thickness, so they
   follow the light and the thing. Nothing is drawn while nothing changes. */
export async function toybox(canvas, opts) {
  const gl = canvas.getContext('webgl2', { antialias: false, alpha: false, powerPreference: 'low-power' });
  if (!gl || !gl.getExtension('EXT_color_buffer_float') && !gl.getExtension('EXT_color_buffer_half_float')) return null;
  const N = opts.things.length;
  const VS = `#version 300 es
  void main(){ vec2 p = vec2((gl_VertexID<<1)&2, gl_VertexID&2); gl_Position = vec4(p*2.-1.,0.,1.); }`;
  const HEAD = `#version 300 es
  precision highp float; precision highp sampler2D; precision mediump sampler2DArray;
  uniform vec2 size, grid; uniform vec4 box; uniform float tine, unit;
  uniform vec4 oA[${N}], oB[${N}], oC[${N}]; uniform float oL[${N}]; uniform sampler2DArray maps;
  vec2 local(int i, vec2 p){ vec2 d=p-oA[i].xy; return vec2(dot(d,oA[i].zw), dot(d,vec2(-oA[i].w,oA[i].z))); }
  vec2 world(int i, vec2 v){ return vec2(oA[i].z*v.x-oA[i].w*v.y, oA[i].w*v.x+oA[i].z*v.y); }
  float hash(vec2 p){ vec3 a=fract(vec3(p.xyx)*.1031); a+=dot(a,a.yzx+33.33); return fract((a.x+a.y)*a.z); }
  vec3 pale(vec3 c, float k){ return mix(c,vec3(dot(c,vec3(.3,.5,.2))),k); }
  float noise(vec2 p){ vec2 i=floor(p),f=fract(p); f=f*f*(3.-2.*f); return mix(mix(hash(i),hash(i+vec2(1,0)),f.x),mix(hash(i+vec2(0,1)),hash(i+vec2(1,1)),f.x),f.y); }
  float lumps(vec2 p){ p+=6.*vec2(noise(p/31.),noise(p/29.+4.)); return (noise(p/130.)-.5)*5.+(noise(p*mat2(.8,.6,-.6,.8)/50.+7.)-.5)*2.4+(noise(p*mat2(.6,.8,-.8,.6)/21.+3.)-.5)*1.15+(noise(p/9.+9.)-.5)*.55+(noise(p*mat2(.8,.6,-.6,.8)/4.2+5.)-.5)*.32; }
  vec2 uvOf(int i, vec2 l){ return l/oB[i].xy*.5+.5; }
  // distance to the outline, positive outside
  float outline(int i, vec2 l){ vec2 c=clamp(l,-oB[i].xy*.985,oB[i].xy*.985); return length(l-c)-(textureLod(maps,vec3(uvOf(i,c),oL[i]+${N}.),0.).r-.5)*oB[i].x; }
  `;
  const PASS = {
    init: HEAD + `uniform vec4 seed; out vec4 o;
    void main(){ vec2 p=gl_FragCoord.xy/grid*size; float h=lumps(p+seed.xy*900.); float e=min(min(p.x-box.x,box.z-p.x),min(p.y-box.y,box.w-p.y)); h+=(3.2+2.5*noise(p/34.+seed.zw*40.))*exp(-max(e,0.)/13.);
      for(int i=0;i<${N};i++){ float d=outline(i,local(i,p)); float in_=dot(local(i,p),oC[i].xy)-oC[i].z, by=smoothstep(-20.*unit,14.*unit,in_); h+=(1.2+2.4*noise(p/21.+float(i)*5.))*exp(-abs(d)/7.)*(1.-by); h+=by*unit*(10.+4.*noise(p/26.+float(i)*3.))*exp(-pow(max(d,0.)/(13.*unit),1.5)); } // a bank where a thing is buried
      o=vec4(h,0,0,1); }`,
    foot: HEAD + `uniform sampler2D sand; uniform vec4 at; out vec4 o; // place, direction, size
    float cap(vec2 p, vec2 b){ return length(p-b*clamp(dot(p,b)/dot(b,b),0.,1.)); }
    void main(){ vec2 p=gl_FragCoord.xy/grid*size, q=p-at.xy; float h=texelFetch(sand,ivec2(gl_FragCoord.xy),0).r, u=at.w; if(dot(q,q)<u*u*1000.){ q=vec2(cos(at.z)*q.x+sin(at.z)*q.y,-sin(at.z)*q.x+cos(at.z)*q.y)/u;
      float d=min(min(cap(q,vec2(19.,0.)),cap(q,vec2(-9.,0.))),min(cap(q,vec2(12.2,8.7)),cap(q,vec2(12.2,-8.7)))); h+=-4.4*u*exp(-d*d/4.2)+1.25*u*exp(-(d-4.6)*(d-4.6)/5.); } o=vec4(h,0,0,1); }`,
    rake: HEAD + `uniform sampler2D sand; uniform vec4 seg, tool; out vec4 o; float worn(vec2 p){ return .62+.5*noise(p/17.); }
    float H(vec2 p){ return texture(sand,p/size).r; }
    void main(){ vec2 p=gl_FragCoord.xy/grid*size; float h=texelFetch(sand,ivec2(gl_FragCoord.xy),0).r; vec2 d=seg.zw-seg.xy; float len=max(length(d),.001); d/=len; vec2 n=vec2(-d.y,d.x);
      vec2 r=p-seg.xy; float t=dot(r,d), s=dot(r,n), W=tool.x; if(t<-1.5||t>len+1.5||abs(s)>W+9.){ o=vec4(h,0,0,1); return; }
      float a=0.; for(int k=-3;k<=3;k++) a+=H(p+n*float(k)*tine/3.5)+H(p+d*float(k)*tine/3.5); a/=14.; a=mix(a,0.,.08);
      float in_=smoothstep(W+.5,W-tine*.8,abs(s))*tool.y; float want=clamp(a,-6.,11.)+tool.z*worn(p)*cos(6.28318*(s+(noise(p/40.)-.5)*3.)/tine);
      float berm=1.1*exp(-pow((abs(s)-W-1.5)/3.,2.)); h=mix(h,want,in_); h=max(h,mix(h,a+berm,(1.-smoothstep(W+.5,W-2.,abs(s)))*step(W,abs(s)+.5)*.6*tool.y)); o=vec4(h,0,0,1); }`,
    push: HEAD + `uniform sampler2D sand; uniform int who; uniform vec2 move; out vec4 o;
    void main(){ vec2 p=gl_FragCoord.xy/grid*size; float h=texelFetch(sand,ivec2(gl_FragCoord.xy),0).r; vec2 l=local(who,p); float d=outline(who,l);
      if(d<1.) h=mix(h,-2.6+.5*lumps(p),.55); else if(d<30.){ vec2 g=vec2(outline(who,l+vec2(2,0))-outline(who,l-vec2(2,0)),outline(who,l+vec2(0,2))-outline(who,l-vec2(0,2))); float f=dot(world(who,normalize(g+1e-4)),move);
        if(f>0.) h+=min(f,6.)*.42*exp(-d/6.5); else h=mix(h,h*.6-.3,clamp(-f*.07,0.,.35)*exp(-d/5.)); }
      o=vec4(clamp(h,-9.,15.),0,0,1); }`,
    slide: HEAD + `uniform sampler2D sand; out vec4 o; const float REST=.62;
    void main(){ ivec2 g=ivec2(gl_FragCoord.xy), M=ivec2(grid)-1; float dx=size.x/grid.x, h=texelFetch(sand,g,0).r, sum=0.;
      for(int i=0;i<8;i++){ ivec2 e=ivec2(i<3?-1:(i<5?0:1), i<3?i-1:(i==3?-1:(i==4?1:i-6))); float df=texelFetch(sand,clamp(g+e,ivec2(0),M),0).r-h, lim=REST*dx*length(vec2(e)); if(df>lim) sum+=(df-lim)*.11; else if(df<-lim) sum-=(-df-lim)*.11; }
      o=vec4(h+sum,0,0,1); }`,
    show: HEAD + `uniform sampler2D sand, grain, wood; uniform sampler2DArray art; uniform float px, frameH; uniform vec4 seed; uniform float detail; out vec4 o;
    uniform vec4 lamp, lamp2; uniform vec3 key, key2, amb, glow; uniform vec2 reach, soft; uniform float ink; // lamp: direction (w=0) or place (w=1). The second one fades in while the first fades out
    float bic(vec2 p){ vec2 t=p/size*grid-.5, f=fract(t), i=floor(t)+.5; vec2 w0=(1.-f)*(1.-f)*(1.-f)/6., w1=(4.-6.*f*f+3.*f*f*f)/6., w3=f*f*f/6., w2=1.-w0-w1-w3; vec2 g0=w0+w1,g1=w2+w3; vec2 a=(i-1.+w1/g0)/grid,b=(i+1.+w3/g1)/grid;
      return g0.y*(g0.x*texture(sand,vec2(a.x,a.y)).r+g1.x*texture(sand,vec2(b.x,a.y)).r)+g1.y*(g0.x*texture(sand,vec2(a.x,b.y)).r+g1.x*texture(sand,vec2(b.x,b.y)).r); }
    float shade(vec2 p, float z, int self, vec2 dir, float tanE, float soft){ // how much of the lamp reaches p at height z
      float lit=1.;
      for(int i=0;i<${N};i++){ if(i==self) continue; float R=length(oB[i].xy), top=oB[i].w+oB[i].z*1.05; if(top<=z) continue; vec2 c=oA[i].xy-p; float al=dot(c,dir), off=abs(c.x*dir.y-c.y*dir.x), far=(top-z)/tanE; if(off>R+soft*far||al<-R||al-R>far) continue;
        float t=max(max(0.,al-R),(oB[i].w-z)/tanE), one=1.;
        for(int k=0;k<22;k++){ if(t>far) break; vec2 l=local(i,p+dir*t); float d=outline(i,l), w=soft*t+.6, bu=oC[i].w*smoothstep(-14.,3.,dot(l,oC[i].xy)-oC[i].z);
          if(d>0.){ one=min(one,mix(.5+.5*clamp(d/w,0.,1.),1.,bu)); t+=max(d,.8); }
          else { float bev=3., hgt=oB[i].w+oB[i].z*(1.-bu)-bu*5., ray=z+t*tanE, sw=w*tanE+.3; one=min(one,max(mix(.5*(1.-clamp(-d/w,0.,1.)),1.,bu),smoothstep(-sw,sw,ray-hgt))); if(one<.02||(-d>bev&&-d>w)) break; t+=max(max(bev,w)*.3,.7); } }
        lit=min(lit,one); }
      vec2 e=vec2(dir.x>0.?(box.z-p.x)/max(dir.x,1e-4):(box.x-p.x)/min(dir.x,-1e-4), dir.y>0.?(box.w-p.y)/max(dir.y,1e-4):(box.y-p.y)/min(dir.y,-1e-4)); float t=min(e.x,e.y), w=(soft*t+1.)*tanE; if(t>0.) lit*=smoothstep(-w,w,z+t*tanE-frameH);
      return lit; }
    vec3 beam(vec4 L, vec3 K, float reach, float soft, vec2 p, float z, int who, vec3 n, out vec3 dir){ // what one lamp gives. who: a thing, 100+ the sand on it, -1 wood, -2 sand
      int self=who>=100?who-100:who; bool sandy=who<0||who>=100; float at=1.; if(L.w>.5){ vec3 d=L.xyz-vec3(p,z); float r=length(d.xy); dir=normalize(d); at=1./(1.+pow(r/reach,2.4)); } else dir=L.xyz;
      if(dot(K,K)<1e-5) return vec3(0); float tanE=max(dir.z/length(dir.xy),.05), nl=max(dot(n,dir),0.)/max(dir.z,.12); nl=min(nl,2.1); nl=mix(1.,nl,sandy?.80:.9)*step(1e-4,nl); if(nl<=0.) return vec3(0);
      vec2 d2=normalize(dir.xy); if(who==-2&&tanE<1.3){ float h=texture(sand,p/size).r, s=1.; for(int k=1;k<=7;k++){ float t=float(k)*1.7; s=min(s,1.-smoothstep(-.25,.35,texture(sand,(p+d2*t)/size).r-h-.15-t*tanE)); } nl*=.25+.75*s; }
      return K*at*nl*shade(p,z,self,d2,tanE,soft); }
    vec3 light(vec2 p, float z, int who, vec3 n, float ao, float shn, out vec3 dir){
      bool sandy=who<0||who>=100; vec3 c=amb*ao*(.55+.45*n.z)*(sandy?1.:mix(2.15,1.,smoothstep(.13,.30,amb.g))), o2; c+=beam(lamp,key,reach.x,soft.x,p,z,who,n,dir);
      if(dot(key2,key2)>1e-5) c+=beam(lamp2,key2,reach.y,soft.y,p,z,who,n,o2); return c+glow*shn; }
    // sand that blew over one side of a thing: how far inside the drift a point is, and how deep the sand lies there
    float drift(int i, vec2 l){ vec2 u=l/unit; return (dot(l,oC[i].xy)-oC[i].z)/unit+(noise(u/36.+float(i)*9.)-.5)*34.+(noise(u*mat2(.8,.6,-.6,.8)/13.+3.)-.5)*9.-(1.-oC[i].w)*50.; }
    float deep(float c){ return c>0.?8.5*(1.-exp(-c/15.)):0.; }
    float dust(int i, vec2 u, float c, float cell, float reach){ vec2 q=u/cell, k=floor(q); float w=float(i)*17.+cell, a=hash(k+w); if(a>exp(c/reach)) return 0.; vec2 o=vec2(.27)+.46*vec2(hash(k+w+7.),hash(k+w+41.)); float R=.30+.20*hash(k+w+3.), aa=.55/(px*unit*cell); return smoothstep(R+aa,R-aa,length((q-k-o)*vec2(1.,.8+.4*a))); }
    float strays(int i, vec2 u, float c){ return max(max(dust(i,u,c,1.55,5.5),dust(i,u*mat2(.8,.6,-.6,.8)+9.,c,1.9,4.)),.9*dust(i,u+5.,c-7.,2.6,6.)); }
    float shine(vec2 p, vec3 n, int self){ // the light of the screen on everything around it
      if(glow.y<.004) return 0.; float s=0.; for(int i=0;i<${N};i++) if(oL[i]==1.&&i!=self){ vec2 l=local(i,p), g=vec2(-.21,-.07)*oB[i].xy; vec2 q=abs(l-g)-oB[i].xy*vec2(.5,.52); float d=length(max(q,0.)), R=oB[i].x; vec2 to=world(i,normalize(g-l+1e-3)); s=exp(-d/(R*.34))*.9*(.55+.9*max(dot(n,normalize(vec3(to,.55))),0.)); s+=.10*exp(-d/(R*1.1)); } return s; }
    vec3 sandAt(vec2 p, vec2 slope, out vec3 n, out vec3 g){ float k=${'${GRAIN}'}; vec2 u=p/k; g=texture(grain,u).rgb/.72; vec2 e=vec2(1.1/k,0.); float gx=texture(grain,u+e.xy).g-texture(grain,u-e.xy).g, gy=texture(grain,u+e.yx).g-texture(grain,u-e.yx).g;
      n=normalize(vec3(-slope-vec2(gx,gy)*2.3,1.)); float fine=hash(floor(p*px)); float mid=noise(p*.92+3.)*.6+noise(p*.47+9.)*.4; vec3 a=vec3(.905,.825,.735)*(1.+(g-1.)*2.4)*(.90+.20*fine)*(.86+.28*mid)*(.97+.06*noise(p/70.)); n=normalize(n+vec3(noise(p*.8)-.5,noise(p.yx*.8+5.)-.5,0.)*.34); return a; }
    void main(){ vec2 p=vec2(gl_FragCoord.x,size.y*px-gl_FragCoord.y)/px; vec3 col, dir;
      bool rail=p.x<box.x||p.y<box.y||p.x>box.z||p.y>box.w;
      vec3 n, g; int first=-1; for(int i=0;i<${N};i++){ vec2 l=local(i,p); if(all(lessThan(abs(l),oB[i].xy))&&outline(i,l)<-2.5) first=i; } // nobody sees what lies under a thing
      if(first>=0) col=vec3(0); else if(rail){ vec2 a=vec2(max(box.x-p.x,p.x-box.z),max(box.y-p.y,p.y-box.w)); vec2 rw=vec2(p.x<size.x*.5?box.x:size.x-box.z, p.y<size.y*.5?box.y:size.y-box.w); vec2 r=a/rw; bool side=r.x>r.y; float in_=side?a.x:a.y;
        vec2 out_=side?vec2(p.x<size.x*.5?-1.:1.,0.):vec2(0.,p.y<size.y*.5?-1.:1.); float wall=opts_wall; float row=side?(p.x<size.x*.5?0.:2.):(p.y<size.y*.5?1.:3.);
        float al=side?p.y:p.x, w=side?rw.x:rw.y; float v=clamp((in_-wall)/(w-wall),0.,1.); vec2 uv=vec2(al/max(size.x,size.y)*(side?1.:1.)+row*.13, (row+.03+.94*v)/4.);
        vec3 t=texture(wood,uv).rgb; vec3 alb=t*t*vec3(.80,.93,1.12); float z=frameH; 
        float mitre=abs(r.x-r.y)*min(rw.x,rw.y); 
        if(in_<wall){ float k=in_/wall; n=normalize(vec3(-out_,.10)); alb=texture(wood,vec2(uv.x,(row+.5)/4.)).rgb; alb*=alb*vec3(.80,.93,1.12); z=frameH*k; alb*=mix(.62,1.,smoothstep(0.,.7,k)); alb=mix(alb,vec3(.8,.74,.64),step(noise(p*.55)+.35*hash(floor(p*px)),.62-k*2.2)*.8); }
        else { float b=exp(-(in_-wall)/1.3); n=normalize(vec3(-out_*b*.8+(t.gb-.72)*.10,1.)); }
        vec3 li=light(p,z,-1,n,1.,shine(p,n,-1)*.55,dir); if(in_<wall){ float dd=max(dot(n,normalize(dir)),0.); li=amb*.8+(key*(lamp.w>.5?.35:1.)+key2*(lamp2.w>.5?.35:1.))*dd+glow*shine(p,n,-1)*.6; }
        li=pale(li,.62)*vec3(.98,1.,1.02); col=alb*li; if(in_>=wall){ col*=.62+.38*smoothstep(.15,1.1,mitre); }
      } else {
        float e=.9, h=bic(p); vec2 sl=vec2(bic(p+vec2(e,0))-bic(p-vec2(e,0)),bic(p+vec2(0,e))-bic(p-vec2(0,e)))/(2.*e); vec3 a=sandAt(p+seed.xy*300.,sl,n,g);
        float ao=1.; for(int i=0;i<${N};i++){ if(length(p-oA[i].xy)>length(oB[i].xy)+60.) continue; float d=outline(i,local(i,p)); if(d>-3.){ vec2 lc=local(i,p); float bury=oC[i].w*smoothstep(-14.,0.,dot(lc,oC[i].xy)-oC[i].z), s=min(oB[i].z*.32,16.)+2.; ao*=1.-.50*(1.-bury)*exp(-max(d,0.)/s)*exp(-oB[i].w/14.); } }
        float ed=min(min(p.x-box.x,box.z-p.x),min(p.y-box.y,box.w-p.y)); ao*=1.-.38*exp(-ed/9.); ao*=clamp(1.+(h-lumps(p))*.02,.8,1.1);
        col=a*light(p,max(h*.6,0.),-2,n,ao,shine(p,n,-1),dir);
      }
      for(int i=max(first,0);i<${N};i++){ vec2 l=local(i,p); if(any(greaterThan(abs(l),oB[i].xy))) continue; vec2 uv=uvOf(i,l); vec4 t=textureLod(art,vec3(uv,oL[i]),max(0.,log2(detail/(2.*max(oB[i].x,oB[i].y)*px))-.35)); vec4 m=textureLod(maps,vec3(uv,oL[i]),0.), q=textureLod(maps,vec3(uv,oL[i]+${N}.),0.); 
        vec3 tn=vec3(m.rg*2.-1.,0.); tn.xy*=1.15; tn.z=sqrt(max(1.-dot(tn.xy,tn.xy),.05)); vec3 nn=normalize(vec3(world(i,tn.xy),tn.z)); float z=oB[i].w+m.b*1.6*oB[i].z;
        float glass=q.g, ka=t.a, cov=-99., heap=0., sh=1.; vec3 sandy=vec3(0);
        if(oC[i].w>.02&&ka>.02&&(dot(l,oC[i].xy)-oC[i].z)/unit-(1.-oC[i].w)*50.>-56.) cov=drift(i,l); // most of a thing is clean, no need to look
        if(cov>-34.){ vec2 u=l/unit; float aa=1./(px*unit); vec3 K=dot(key,key)>=dot(key2,key2)?lamp.xyz-vec3(p,z)*lamp.w:lamp2.xyz-vec3(p,z)*lamp2.w; vec2 to=normalize(K.xy), tl=vec2(dot(to,oA[i].zw),dot(to,vec2(-oA[i].w,oA[i].z)))*unit; float tanE=max(K.z/length(K.xy),.12);
          heap=smoothstep(-.6-aa,.6+aa,cov+(noise(u/1.25+float(i))-.5)*3.4+(noise(u/3.7+5.)-.5)*5.); heap=max(heap,strays(i,u,min(cov,0.)));
          if(heap<1.){ float s=0.; for(int k=1;k<=3;k++){ float d=float(k)*2.6; s=max(s,smoothstep(-.4,1.2,deep(drift(i,l+tl*d))-d*tanE)); } s=max(s,strays(i,u+tl/unit*1.1,min(cov,0.))*.8); sh=(1.-.42*s)*(1.-.22*exp(min(cov,0.)/4.)); }
          if(heap>0.){ float e=1.6*unit; vec2 gr=vec2(deep(drift(i,l+vec2(e,0.))),deep(drift(i,l+vec2(0.,e))))-deep(cov); vec2 gs=vec2(bic(p+vec2(e,0.))-bic(p-vec2(e,0.)),bic(p+vec2(0.,e))-bic(p-vec2(0.,e)))/(2.*e)*step(.99,oC[i].w); vec3 s2, gg, a=sandAt(mix(l+float(i)*77.,p+seed.xy*300.,step(.99,oC[i].w)),world(i,gr/1.6)+gs,s2,gg); float rim=exp(-max(cov,0.)/5.); a*=1.-.10*rim; sandy=a*.97*light(p,z*.25,i+100,s2,1.,shine(p,s2,-1)*.8,dir); } }
        if(heap>=1.){ col=mix(col,sandy,ka); continue; }
        vec3 alb=t.rgb/max(t.a,.01); alb*=alb; vec3 li=light(p,z,i,nn,.92,shine(p,nn,i),dir); vec3 c=alb*pale(li,.42);
        vec3 hv=normalize(dir+vec3(0,0,1)); float sp=q.b; c+=key*pow(max(dot(nn,hv),0.),mix(26.,90.,glass))*sp*(glass>.5?.10:.16)*step(.05,li.r);
        if(glass>.02){ float r=length((uv-vec2(.398,.462))/vec2(.34,.40)); vec3 em=glow*min(alb.g/.19,1.35)*(1.30-.62*r*r)+glow.y*vec3(.10,.10,.09)*(1.-r*r); c=mix(c,c*(1.-.6*min(glow.y,1.))+em,glass); }
        col=mix(col,mix(c*sh,sandy,heap),ka);
      }
      if(rail&&first<0){ // the names are painted on the wood: dark paint needs light wood, light paint needs dark wood, at every hour
        float Y=dot(col,vec3(.2126,.7152,.0722))+1e-4, dark=.125*(1.-exp(-Y/.125)), day=pow(pow(Y,4.)+.0154,.25); vec2 e=vec2(max(box.x-p.x,p.x-box.z),max(box.y-p.y,p.y-box.w)); col*=mix(max(e.x,e.y)>9.?day:Y,dark,smoothstep(.45,.55,ink))/Y; }
      col=max(col,0.); col=col/(1.+max(col-.82,0.)*.55); o=vec4(pow(col,vec3(1./2.2))+(hash(gl_FragCoord.xy)-.5)/255.,1.); }`.replace('opts_wall', opts.wall.toFixed(1)).replace('${GRAIN}', opts.grain.toFixed(1))
  };
  const progs = {};
  const vs = gl.createShader(gl.VERTEX_SHADER); gl.shaderSource(vs, VS); gl.compileShader(vs);
  for (const k in PASS) { const fs = gl.createShader(gl.FRAGMENT_SHADER), p = gl.createProgram(); gl.shaderSource(fs, PASS[k]); gl.compileShader(fs); gl.attachShader(p, vs); gl.attachShader(p, fs); gl.linkProgram(p); progs[k] = { p, fs }; }
  const bg = gl.getExtension('KHR_parallel_shader_compile'); if (bg) for (const k in progs) while (!gl.getProgramParameter(progs[k].p, bg.COMPLETION_STATUS_KHR)) await new Promise(f => setTimeout(f, 12));
  for (const k in progs) { const { p, fs } = progs[k]; if (!gl.getProgramParameter(p, gl.LINK_STATUS)) { console.error(k, gl.getShaderInfoLog(fs)); return null; }
    const u = {}; for (let i = 0, n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i < n; i++) { const a = gl.getActiveUniform(p, i).name.replace('[0]', ''); u[a] = gl.getUniformLocation(p, a); } progs[k].u = u; }
  gl.bindVertexArray(gl.createVertexArray());
  const params = (T, min, wrap) => { for (const [a, b] of [[gl.TEXTURE_MIN_FILTER, min], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, wrap], [gl.TEXTURE_WRAP_T, wrap]]) gl.texParameteri(T, a, b); };
  const field = (w, h) => { const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, w, h, 0, gl.RGBA, gl.HALF_FLOAT, null); params(gl.TEXTURE_2D, gl.LINEAR, gl.CLAMP_TO_EDGE); return t; };
  const picture = (src, wrap, mip) => { const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, src); params(gl.TEXTURE_2D, mip ? gl.LINEAR_MIPMAP_LINEAR : gl.LINEAR, wrap); if (mip) gl.generateMipmap(gl.TEXTURE_2D); return t; };
  const Q = opts.detail, lv = Math.floor(Math.log2(Q)) + 1;
  const art = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D_ARRAY, art); gl.texStorage3D(gl.TEXTURE_2D_ARRAY, lv, gl.RGBA8, Q, Q, N); params(gl.TEXTURE_2D_ARRAY, gl.LINEAR_MIPMAP_LINEAR, gl.CLAMP_TO_EDGE);
  const an = gl.getExtension('EXT_texture_filter_anisotropic'); if (an) gl.texParameteri(gl.TEXTURE_2D_ARRAY, an.TEXTURE_MAX_ANISOTROPY_EXT, 4);
  const maps = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D_ARRAY, maps); gl.texStorage3D(gl.TEXTURE_2D_ARRAY, 1, gl.RGBA8, 256, 256, N * 2); params(gl.TEXTURE_2D_ARRAY, gl.LINEAR, gl.CLAMP_TO_EDGE);
  { const c = new OffscreenCanvas(256, 256), g = c.getContext('2d', { willReadFrequently: true }); for (let r = 0; r < 2; r++) for (let i = 0; i < N; i++) { g.drawImage(opts.maps, i * 256, r * 256, 256, 256, 0, 0, 256, 256); gl.texSubImage3D(gl.TEXTURE_2D_ARRAY, 0, 0, 0, r * N + i, 256, 256, 1, gl.RGBA, gl.UNSIGNED_BYTE, g.getImageData(0, 0, 256, 256)); } }
  const blank = new ImageData(1, 1); blank.data.set([184, 184, 184, 255]); const sky = new ImageData(1, 1); sky.data.set([169, 211, 230, 255]);
  let grain = picture(blank, gl.REPEAT), wood = picture(sky, gl.REPEAT);
  const fbo = gl.createFramebuffer(); let W, H, gw, gh, px, inner, A, B, seed = [0, 0, 0, 0], awake = 0, raf = 0, slow = 0, scale = 1, last = 0, dirty = 0;
  const things = opts.things, order = things.map((_, i) => i);
  function use(k, target, w, h) {
    const { p, u } = progs[k]; gl.useProgram(p);
    if (target) { gl.bindFramebuffer(gl.FRAMEBUFFER, fbo); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, target, 0); } else gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, w, h); gl.uniform2f(u.size, W, H); u.grid && gl.uniform2f(u.grid, gw, gh); u.box && gl.uniform4f(u.box, ...inner); u.tine && gl.uniform1f(u.tine, opts.tine()); u.unit && gl.uniform1f(u.unit, opts.unit()); u.seed && gl.uniform4f(u.seed, ...seed);
    const T = order.map(i => things[i]);
    u.oA && gl.uniform4fv(u.oA, T.flatMap(t => [t.x, t.y, Math.cos(t.r), Math.sin(t.r)])); u.oB && gl.uniform4fv(u.oB, T.flatMap(t => [t.w / 2 * t.s, t.h / 2 * t.s, t.thick * t.w, t.z]));
    u.oC && gl.uniform4fv(u.oC, T.flatMap(t => [Math.cos(t.drift[0]), Math.sin(t.drift[0]), t.drift[1] * t.w, t.dust])); u.oL && gl.uniform1fv(u.oL, order);
    put(u, 'maps', maps, 5, gl.TEXTURE_2D_ARRAY); return u;
  }
  const put = (u, name, t, unit, kind = gl.TEXTURE_2D) => { if (!u[name]) return; gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(kind, t); gl.uniform1i(u[name], unit); };
  const draw = () => gl.drawArrays(gl.TRIANGLES, 0, 3);
  const step = (k, set) => { const u = use(k, B, gw, gh); put(u, 'sand', A, 0); set && set(u); draw(); [A, B] = [B, A]; };
  function layout(s) {
    W = canvas.clientWidth; H = canvas.clientHeight; inner = opts.inner(); seed = s;
    const cell = Math.max(1.25, Math.sqrt(W * H / 780000)); gw = Math.round(W / cell); gh = Math.round(H / cell); resize();
    [A, B].forEach(t => t && gl.deleteTexture(t)); A = field(gw, gh); B = field(gw, gh);
    use('init', A, gw, gh); draw(); for (let i = 0; i < 8; i++) step('slide');
  }
  function resize() { px = Math.min(devicePixelRatio || 1, 2) * scale; canvas.width = Math.round(W * px); canvas.height = Math.round(H * px); }
  function paint() {
    const u = use('show', null, canvas.width, canvas.height), l = opts.light(); put(u, 'sand', A, 0); put(u, 'grain', grain, 1); put(u, 'wood', wood, 2); put(u, 'art', art, 3, gl.TEXTURE_2D_ARRAY);
    gl.uniform4f(u.lamp, ...l.lamp); gl.uniform3f(u.key, ...l.key); gl.uniform4f(u.lamp2, ...l.lamp2); gl.uniform3f(u.key2, ...l.key2); gl.uniform3f(u.amb, ...l.amb); gl.uniform3f(u.glow, ...l.glow); gl.uniform2f(u.reach, ...l.reach); gl.uniform2f(u.soft, ...l.soft); gl.uniform1f(u.ink, l.ink); gl.uniform1f(u.px, canvas.height / H); gl.uniform1f(u.frameH, opts.frameH); gl.uniform1f(u.detail, Q); draw();
  }
  function frame(now) {
    raf = 0; if (document.hidden) return; const more = opts.tick && opts.tick(now); if (dirty > 0) { step('slide'); step('slide'); dirty--; } paint();
    if (last && now - last > 34) slow++; else slow = Math.max(0, slow - .5); last = now; if (slow > 14) { if (scale > .5) { scale *= .8; slow = 0; resize(); } else if (slow > 60) return opts.tooSlow(); }
    if (--awake > 0 || more) raf = requestAnimationFrame(frame); else { last = 0; if (scale < 1 && opts.settle) { const k = scale; scale = 1; resize(); paint(); scale = k; } }
  }
  const wake = (n = 1) => { if (!A) return; awake = Math.max(awake, n); if (!raf) { if (scale < 1) resize(); raf = requestAnimationFrame(frame); } };
  return {
    layout, wake, order, paint, detail: Q,
    skin(i, c) { gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D_ARRAY, art); gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true); gl.texSubImage3D(gl.TEXTURE_2D_ARRAY, 0, 0, 0, i, Q, Q, 1, gl.RGBA, gl.UNSIGNED_BYTE, c); gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false); gl.generateMipmap(gl.TEXTURE_2D_ARRAY); wake(); },
    ground(g, w) { gl.activeTexture(gl.TEXTURE1); if (g) grain = picture(g, gl.REPEAT, true); if (w) wood = picture(w, gl.REPEAT, true); wake(); },
    rake(x0, y0, x1, y1, half, strength = 1, deep = 1.5) { step('rake', u => { gl.uniform4f(u.seg, x0, y0, x1, y1); gl.uniform4f(u.tool, half, strength, deep, 0); }); dirty = 20; wake(24); },
    foot(x, y, a, u) { step('foot', q => gl.uniform4f(q.at, x, y, a, u)); wake(2); },
    push(i, dx, dy) { step('push', u => { gl.uniform1i(u.who, order.indexOf(i)); gl.uniform2f(u.move, dx, dy); }); dirty = 20; wake(24); },
    top(i) { order.splice(order.indexOf(i), 1); order.push(i); }, get lost() { return gl.isContextLost(); }, info: () => ({ gw, gh, W, H, px, scale, awake })
  };
}
