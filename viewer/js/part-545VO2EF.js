import{a as ve,g as pe,h as xe,o as ge}from"./part-EY4H6OBZ.js";import{Aa as ce,Pa as fe,eh as de,gd as ue,l as ae,m as re,n as ne,nd as O,oa as ie,pf as me,qd as he,va as le,ya as se}from"./part-LBC2TK5V.js";var be=(e,i)=>2*Math.round(64*e)+Math.min(.999,Math.max(0,i*.5+.5));var ye=`
#ifdef USE_INSTANCING
  if(extra.y>1.5) { mat3 m=mat3(modelMatrix)*mat3(instanceMatrix); vLabel=vec4(normalize(m*vec3(1.,0.,0.)),(m*vec3(0.,position.yz)).y*length(puv)/max(length(position.yz),1e-4)); vPaint.w=.33*(1.+vLabel.w); } /* a wheel bears no plate: there its axle stands, outwards, in the world, and how high over it the point is, in radii */
#endif
`,we=`
#ifdef USE_INSTANCING
  if(abs(look.x-${16 .toFixed(1)})<.5&&instanceStyle.y<.004) transformed=vec3(0.);
#endif
`,Ee=`
bool onWheel=false; float wheelRough=.8,wheelMetal=0.,wheelDeep=0.,wheelThere=1.,wheelHouse=1.; // wheelHouse: what the arch leaves of the light: the tread and the inner side sit in it, the face and what one sees through it hardly (rays on two cars: .45 of the light on the tread below, .1 from the axle up, .8 to .95 on the face)
const float SKIN_ROWS=1./2048.,TREAD_AT=160.;
/** rows: from, how many; at: x round (turns of the picture), y 0..1 down the part; the two rows of the picture (height, tone) in one go. smear: the turning takes the mean along the way round */
vec2 skin(vec2 at,vec2 dx,vec2 dy,float from,float rows,float smear){
  vec2 k=vec2(1.,rows*SKIN_ROWS); dx*=k; dy*=k; float x=fract(at.x),y=clamp(at.y*rows,.6,rows-.6); dx.x+=smear*.12;
  return vec2(textureGrad(uGlyph,vec2(x,(from+y)*SKIN_ROWS),dx,dy).b,textureGrad(uGlyph,vec2(x,(264.+from+y)*SKIN_ROWS),dx,dy).b)*255.-128.; }
void wheel(float role,inout vec3 colour,float px){
  vec2 q=vPuv; float r=length(q),k=floor(vExtra.y*.5),h=k/64.,across=(vExtra.y-2.*k)*2.-1.,smear=vOpt.y; onWheel=true; wheelHouse=mix(mix(.48,.12,smoothstep(-.7,.15,vLabel.w)),.9,r<h?smoothstep(-.9,-.3,across):smoothstep(.70,.90,across));
  vec2 dx=dFdx(q),dy=dFdy(q),turn=vec2(q.y,-q.x)/max(r*r,1e-3)*.3183; /* a step in q as a share of half the way round */ float tx=dFdx(across),ty=dFdy(across);
  if(role==8.||role==9.&&r>h){ // the tyre
    float s=clamp((r-h)/(1.-h),0.,1.),u=atan(-q.y,q.x)*.3183*(across<0.?-1.:1.),on=smoothstep(.74,.86,abs(across)); /* 1 on the sidewall, 0 on the tread */
    vec2 ax=vec2(-dot(dx,turn),0.),ay=vec2(-dot(dy,turn),0.); float sx=dot(dx,q)/r/(1.-h),sy=dot(dy,q)/r/(1.-h);
    vec2 side=skin(vec2(u,1.-s),vec2(ax.x,-sx),vec2(ay.x,-sy),0.,TREAD_AT,smear),tread=skin(vec2(u,across*.6+.5),vec2(ax.x,tx*.6),vec2(ay.x,ty*.6),TREAD_AT,96.,smear),both=mix(tread,side,on);
    float dust=max(1.-on,smoothstep(.55,1.,s)*.45)+.16*(1.-smoothstep(0.,.2,s)); labelRise=both.x/16.*(1.-smoothstep(.7,2.2,px*1e3))*(1.-smear);
    colour=mix(vec3(.034,.034,.035),vec3(.074,.069,.062),dust)*max(.12,1.+both.y/128.)/max(vColor.rgb,vec3(.004)); /* the colour of the vertex comes on top of it (color_fragment) and is that of rubber already: a tyre was rubber times rubber, .002, a black hole */ wheelRough=.88; wheelMetal=0.; wheelDeep=(1.-across)*.5; return; }
  if(role==${16 .toFixed(1)}){ wheelThere=smear; wheelDeep=.1; wheelMetal=vLook.w; wheelRough=vLook.z; return; }
  // the rim, its bolts and what lies behind it
  wheelDeep=clamp((1.-across)*.5,0.,1.); float brake=max(smoothstep(.80*h,.97*h,r)*.55,1.-smoothstep(.0,.34*h,r))*smoothstep(.02,.2,wheelDeep);
  float metal=vLook.w; colour=mix(colour,vec3(.10,.085,.07),.42*brake); wheelMetal=metal*(1.-.5*brake);
  wheelRough=mix(vLook.z,max(vLook.z,.62),brake); }
`,ze=`
vec3 wheelMirrors(vec3 r,float rough){ float a=dot(r,vLabel.xyz),out_=a/sqrt(max(1.-a*a,.01)),need=(.03+.2*wheelDeep)/.25,sees=smoothstep(need-.35,need+.35,out_); return coatedEnvironment(r,min(1.,rough*1.35))*mix(.10,1.,sees); }
`;function Ze(e,{tyre:i}){let a=e.attributes.position,r=e.attributes.look,t=e.attributes.puv,p=e.attributes.extra,s=a.count,f=0,h=0,l=0,d=!1;for(let o=0;o<s;o++)f=Math.max(f,Math.hypot(a.getY(o),a.getZ(o))),h=Math.max(h,Math.abs(a.getX(o))),r.getX(o)===i&&(d=!0);if(d)for(let o=0;o<s;o++)r.getX(o)!==i&&(l=Math.max(l,Math.hypot(a.getY(o),a.getZ(o))/f));l>.45&&l<.85||(l=.7);for(let o=0;o<s;o++)t.setXY(o,a.getY(o)/f,a.getZ(o)/f),p.setY(o,be(l,a.getX(o)/h));return l}var V=9,P=180,T=28,Fe=.035;function Ke(e,{tyre:i,rim:a}){let r=e.attributes,t=r.position,p=r.look,s=r.color,f=e.index,h=t.count,l=0,d=0;for(let v=0;v<h;v++)l=Math.max(l,Math.hypot(t.getY(v),t.getZ(v))),d=Math.max(d,Math.abs(t.getX(v)));let o=.05*l,m=a*l*.97,c=Array.from({length:V*P},()=>null),y=(m-o)/(V-1);for(let v=0;v<f.count;v+=3){let n=[0,1,2].map(b=>f.getX(v+b));if(p.getX(n[0])===i)continue;let[u,k,g]=n.map(b=>[t.getX(b),t.getY(b),t.getZ(b)]),E=Math.max(...[[u,k],[k,g],[g,u]].map(([b,M])=>Math.hypot(b[1]-M[1],b[2]-M[2]))),L=Math.min(64,Math.ceil(E/(l*.018))),I=p.getY(n[0])>.5,D=I?[.4,.4,.41]:[0,1,2].map(b=>s.getComponent(n[0],b)),W=p.getW(n[0]),F=s.itemSize>3?(s.getW(n[0])+s.getW(n[1])+s.getW(n[2]))/3:1;for(let b=0;b<=L;b++)for(let M=0;M<=L-b;M++){let Z=L-b-M,H=Q=>(u[Q]*b+k[Q]*M+g[Q]*Z)/L,ee=H(1),te=H(2),Ie=Math.hypot(ee,te),K=Math.round((Ie-o)/y);if(K<0||K>=V)continue;let J=K*P+Math.floor((Math.atan2(ee,te)/(2*Math.PI)+1)*P)%P,oe=H(0);(!c[J]||oe>c[J].x)&&(c[J]={x:oe,tint:D,metal:W,open:F})}}let w=Array.from({length:V},(v,n)=>{let u=c.slice(n*P,(n+1)*P),k=Math.max(-d,...u.map(E=>E?.x??-d)),g={x:k+.0015,colour:[0,0,0],metal:0,share:0,open:0};for(let E of u){let L=E&&E.x>k-Fe,I=(L?1:.22)/P;L&&(g.share+=1/P),E&&(E.tint.forEach((D,W)=>g.colour[W]+=D*I),L&&(g.metal+=E.metal/P),g.open+=E.open/P)}return g}),z={},_=V*T;for(let[v,n]of Object.entries(r)){let u=new Float32Array((h+_)*n.itemSize);u.set(n.array.subarray(0,h*n.itemSize)),z[v]=u}let A=(v,n,u)=>z[v]?.set(u,n*u.length);w.forEach((v,n)=>{let u=w[Math.max(0,n-1)],k=w[Math.min(V-1,n+1)],g=(k.x-u.x)/(y*(Math.min(V-1,n+1)-Math.max(0,n-1))),E=1/Math.hypot(1,g),L=o+y*n;for(let I=0;I<T;I++){let D=I/T*2*Math.PI,W=Math.sin(D),F=Math.cos(D),b=h+n*T+I;A("position",b,[v.x,W*L,F*L]),A("normal",b,[E,-g*E*W,-g*E*F]),A("color",b,s.itemSize>3?[...v.colour,v.open]:v.colour),A("look",b,[16,0,.45,v.metal*.8]),A("far",b,[...v.colour,0]),A("extra",b,[1,be(a,v.x/d)]),A("puv",b,[W*L/l,F*L/l])}});let G=Array.from(f.array);for(let v=0;v<V-1;v++)for(let n=0;n<T;n++){let u=h+v*T+n,k=h+v*T+(n+1)%T;G.push(u,u+T,k,k,u+T,k+T)}let N=e.clone();for(let v in z)N.setAttribute(v,new r[v].constructor(z[v],r[v].itemSize));return N.setIndex(G),N.userData.rows=w,N.computeBoundingSphere(),N}var x={tail:1,low:2,high:4,brake:8,left:16,right:32,reverse:64,day:128,red:262144,blue:524288,leftWorks:1048576,rightWorks:2097152},Qe=e=>{let i=0;for(let a in x)e[a]&&(i|=x[a]);return i},et=e=>e?x.tail|x.low:x.day,Me=256,Re=8192,j=31,tt=e=>({turn:e&48?1-(e/Me|0)%32/j:0,brake:e&8?1-(e/Re|0)%32/j:0}),Oe=.5;function ot(e,i,a,r){let t=e.burning??={turn:0,brake:0,side:0,hush:0},p=i&48,s=i&8;p?(t.side=p,t.hush=Oe):t.hush-=a;let f=(l,d)=>l+((d?1:0)-l)*(1-Math.exp(-a/(d?.045:.075)));r?(t.turn=p?Math.min(1,t.turn+a/.17):0,t.brake=s?1:0):(t.turn=f(t.turn,p),t.brake=f(t.brake,s));let h=i&-57;return t.hush>0&&(h+=(t.side&16?x.leftWorks:0)+(t.side&32?x.rightWorks:0)),t.turn>.04&&(h+=t.side+Me*Math.round(j*(1-t.turn))),t.brake>.04&&(h+=8+Re*Math.round(j*(1-t.brake))),h}var at=(e,i=0)=>{let a=(e*1.6+i)%1,r=a<.5,t=a%.5*2;return t<.3||t>.4&&t<.7?r?x.red:x.blue:0},rt=(e,i=0)=>(e*1.5+i)%1<.5,Y=[1,.05,.03],B=[1,.36,.03],C=[1,.93,.82],X=10,R=[-99,99,-99,99],q=.3,$=(e,i,a,r)=>[X-1-i,X-1-e,a,r],Pe=[{role:7,bit:x.tail,side:0,zone:$(-1,99,q,2),colour:Y,day:.35,night:2.2},{role:7,bit:x.brake,side:0,zone:$(-1,99,q,99),colour:Y,day:2.6,night:5},{role:7,bit:x.reverse,side:0,zone:$(.6,1.02,-.5,q),colour:C,day:2,night:4},{role:6,bit:x.tail,side:0,zone:$(.2,99,-9,9),colour:C,day:0,night:6},{role:6,bit:x.low,side:0,zone:$(.2,.65,-9,9),colour:C,day:2.2,night:3},{role:6,bit:x.high,side:0,zone:$(.65,99,-9,9),colour:C,day:4,night:10},{role:-3,bit:x.tail,side:0,zone:R,colour:C,day:.25,night:1.6},{role:-4,bit:x.red,side:0,zone:R,colour:[1,.04,.03],day:9,night:12},{role:-5,bit:x.blue,side:0,zone:R,colour:[.05,.16,1],day:11,night:14},{role:-2,bit:x.reverse,side:0,zone:R,colour:C,day:2,night:4},...[[x.left,1],[x.right,-1]].flatMap(([e,i])=>[{role:7,bit:e,side:i,zone:$(-1,.6,-.5,q),colour:B,day:3,night:4},{role:6,bit:e,side:i,zone:$(-1,.2,-9,9),colour:B,day:3,night:4},{role:-1,bit:e,side:i,zone:R,colour:B,day:3,night:4}])],We=x.day|x.tail|x.low,nt=[...[[x.left,x.leftWorks,1],[x.right,x.rightWorks,-1]].flatMap(([e,i,a])=>[{role:-6,bit:We,unless:e|i,side:a,zone:R,colour:C,day:3,night:1.8},{role:-6,bit:e,side:a,zone:R,colour:B,day:3,night:2.4},{role:-10,bit:e,side:a,zone:R,colour:B,day:3.3,night:2.5}]),{role:-7,bit:x.low,side:0,zone:R,colour:C,day:4.6,night:6},{role:-8,bit:x.high,side:0,zone:R,colour:C,day:6.6,night:9},{role:-9,bit:x.tail,side:0,zone:R,colour:Y,day:.45,night:.55},{role:-9,bit:x.brake,side:0,zone:R,colour:Y,day:3.7,night:4.2},{role:-10,bit:x.reverse,side:0,zone:R,colour:C,day:3.5,night:2.9},{role:-2,bit:x.reverse,side:0,zone:R,colour:C,day:3.5,night:2.9},...[[x.left,1],[x.right,-1]].map(([e,i])=>({role:-1,bit:e,side:i,zone:R,colour:B,day:3.3,night:2.5})),{role:-11,bit:x.tail,side:0,zone:R,colour:Y,day:.1,night:.1},Pe.find(e=>e.role===-3)],Se={lamp:"front",tail:"rear"};function it(e,i){let a={};for(let r of["lamp","tail"]){let t=(e[r]||[]).filter(c=>Math.abs(c[0])>c[3]*.35&&c[1]>(i?.[Se[r]]?.above??(r==="tail"?0:-1/0)));if(!t.length)continue;r==="lamp"&&Ge(t);let p=c=>{let y=t.map(_=>[c?_[1]:Math.abs(_[0]),_[2]]).sort((_,A)=>_[0]-A[0]),w=y.reduce((_,A)=>_+A[1],0),z=_=>{let A=0;for(let G of y)if((A+=G[1])>=_*w)return G[0];return y.at(-1)[0]};return[z(c?.1:.03),z(c?.9:.97)]},[s,f]=p(0),[h,l]=p(1),d=(l-h)*.12,o=a[r]={inner:s,outer:f+.01,low:h-d,high:l+d},m=(l-h)*.35;o.edge=De(t.filter(c=>c[1]>=h-m&&c[1]<=l+m),o,i?.[Se[r]]?.edges==="straight"),o.cover=He(t.filter(c=>c[1]>=h-m&&c[1]<=l+m),o,r==="lamp"?1:-1)}return a}function He(e,i,a){let p=new Map;for(let o of e){if(o.length<5)continue;let[m,c]=Le(i,Math.abs(o[0]),o[1]),y=X-m;if(y<0||y>1||c<0||c>1)continue;let w=Math.min(8,y*9|0)+9*Math.min(4,c*5|0),z=o[4]*a;p.get(w)?.[2]>=z||p.set(w,[y,c,z])}if(p.size<6)return[0,0,0,0,0,0];let s=6,f=Array.from({length:s},(o,m)=>Array.from({length:s+1},(c,y)=>m===y?m>2?.15:1e-4:0)),h=[...p.values()],l=h.reduce((o,m)=>o+m[2],0)/h.length;for(let[o,m,c]of h){let y=[1,o,m,o*o,m*m,o*m];for(let w=0;w<s;w++){for(let z=0;z<s;z++)f[w][z]+=y[w]*y[z];f[w][s]+=y[w]*(c-l)}}for(let o=0;o<s;o++){let m=o;for(let c=o+1;c<s;c++)Math.abs(f[c][o])>Math.abs(f[m][o])&&(m=c);[f[o],f[m]]=[f[m],f[o]];for(let c=0;c<s;c++)if(c!==o){let y=f[c][o]/f[o][o];for(let w=o;w<=s;w++)f[c][w]-=y*f[o][w]}}let d=f.map((o,m)=>o[s]/o[m]);return d[0]+=l,d}function Ge(e){let i=e.sort((t,p)=>t[1]-p[1]),a=[[]];for(let t of i){let p=a.at(-1);p.length&&t[1]-p.at(-1)[1]>.04?a.push([t]):p.push(t)}let r=a.sort((t,p)=>p.reduce((s,f)=>s+f[2],0)-t.reduce((s,f)=>s+f[2],0))[0].slice();e.length=0,e.push(...r)}var U=10;function De(e,i,a){let r=Array.from({length:U},()=>[]);for(let s of e){let f=(i.outer-Math.abs(s[0]))/Math.max(.05,i.outer-i.inner);f>=0&&f<=1&&r[Math.min(U-1,Math.floor(f*U))].push(s)}let t=r.map(s=>{if(!s.length)return null;let f=s.sort((d,o)=>d[1]-o[1]),h=f.reduce((d,o)=>d+o[2],0),l=d=>{let o=0;for(let m of f)if((o+=m[2])>=d*h)return m[1];return f.at(-1)[1]};return[l(.05),l(.95)]});if(a){let s=t.flatMap((d,o)=>d?[o]:[]),f=s.length,h=s.reduce((d,o)=>d+o,0)/f,l=[0,1].map(d=>{let o=s.reduce((c,y)=>c+t[y][d],0)/f,m=s.reduce((c,y)=>c+(y-h)*(t[y][d]-o),0)/Math.max(1e-6,s.reduce((c,y)=>c+(y-h)**2,0));return c=>o+m*(c-h)});return t.map((d,o)=>[l[0](o),Math.max(l[0](o)+.04,l[1](o))])}let p=t.map((s,f)=>{if(s)return s;for(let h=1;h<U;h++)for(let l of[f-h,f+h])if(t[l])return t[l];return[i.low,i.high]});return p.map((s,f)=>[0,1].map(h=>{let l=d=>p[Math.max(0,Math.min(U-1,d))][h];return(l(f-1)+2*l(f)+l(f+1))/4}))}var Ae=(e,i)=>{if(!e.edge)return[e.low,e.high];let a=Math.max(0,Math.min(U-1,i*U-.5)),r=Math.min(U-2,Math.floor(a));return[0,1].map(t=>e.edge[r][t]+(e.edge[r+1][t]-e.edge[r][t])*(a-r))},lt=(e,i,a,r)=>{let t=e.cover,p=Math.max(0,Math.min(1,(e.outer-i)/Math.max(.05,e.outer-e.inner))),s=Math.max(0,Math.min(1,Le(e,i,a)[1]));return t?t[0]+t[1]*p+t[2]*s+t[3]*p*p+t[4]*s*s+t[5]*p*s-r:1/0},st=(e,i,a)=>{let[r,t]=Ae(e,i);return[e.outer-i*(e.outer-e.inner),r+a*(t-r)]},Le=(e,i,a)=>{let r=(e.outer-Math.abs(i))/Math.max(.05,e.outer-e.inner),[t,p]=Ae(e,r);return[(i<0?-1:1)*(X-Math.min(X-1,r)),(a-t)/Math.max(.03,p-t)]};var $e=3,Ue=256,Be=128;function ft(e,i){let a=new he(e,Ue,Be,i);return a.format=fe,a.type=ce,a.minFilter=se,a.magFilter=le,a.wrapS=a.wrapT=ie,a.anisotropy=4,a.generateMipmaps=!0,a.needsUpdate=!0,a.onUpdate=()=>{a.image.data=null,a.onUpdate=null},a}function _e(e){let i=r=>new O(...r),a=r=>new ue(...r);return{lensMap:{value:e.pictures},lensRole:{value:new O(...e.roles,e.runs?1:0,e.sunk)},lensSize:{value:e.size.map(i)},lensCover:{value:e.cover.flatMap(r=>[a(r.slice(0,3)),a(r.slice(3))])},lensShine:{value:e.shine.flatMap(r=>r.map(t=>i([t[0]*t[3],t[1]*t[3],t[2]*t[3],t[4]/Math.max(t[3],.001)])))}}}var ke=`varying vec4 vCarX; varying vec3 vCarY;
`,Ne=`{ mat3 M=mat3(modelViewMatrix);
#ifdef USE_INSTANCING
  M=M*mat3(instanceMatrix);
#endif
  vCarX=vec4(normalize(M[0]),position.z); vCarY=normalize(M[1]); }`,Te=`
varying vec4 vCarX; varying vec3 vCarY;
uniform mediump sampler2DArray lensMap; uniform vec4 lensRole; /* roles of the front and the rear lamps; the indicator runs; m behind the cover where the front picture hangs */ uniform vec4 lensSize[2]; uniform vec3 lensCover[4]; uniform vec4 lensShine[8];
bool lensOn=false; vec3 lensN=vec3(0.,0.,1.),lensMirror=vec3(0.),lensBack=vec3(0.),lensLit=vec3(0.); float lensRough=.1;
/** levels: how far each of the four lamps of this cluster is on. run: how far a running indicator has got from the inner end outwards */
void lens(float role,vec2 at,vec4 levels,float run,vec3 view,vec3 rest,inout vec3 colour){
  int k=role==lensRole.x?0:1; vec4 size=lensSize[k]; vec3 a=lensCover[k*2],b=lensCover[k*2+1]; float side=at.x<0.?-1.:1.,u=10.-abs(at.x),v=at.y,out1=k==0?1.:-1.; lensOn=true;
  vec3 X=normalize(vCarX.xyz)*side,Y=normalize(vCarY),Z=normalize(cross(vCarX.xyz,vCarY))*out1; float cu=clamp(u,0.,1.),cv=clamp(v,0.,1.);
  vec3 n=normalize(vec3((a.y+2.*b.x*cu+b.z*cv)/size.x,-(a.z+2.*b.y*cv+b.z*cu)/size.y,1.)); // x outwards from the middle of the car, y up, z out of the car
  lensN=normalize(X*n.x+Y*n.y+Z*n.z); vec3 e=vec3(dot(view,X),dot(view,Y),dot(view,Z)); float facing=max(dot(e,n),.3);
  vec3 into=n-e/facing,T=normalize(vec3(-n.z,0.,n.x)); vec2 go=vec2(dot(into,T)*abs(T.x)/size.x,into.y/size.y)*size.z; // the way along the cover to what lies as deep as the housing
  bool own=size.w>.5&&k==0; float depth=own?dot(vec3(1.,cu,cv),a)+dot(b,vec3(cu*cu,cv*cv,cu*cv))-vCarX.w:0.; /* of the model's own face behind the cover: back along the ray to where the picture hangs, or the picture would tear along the walls of the housing */
  if(lensRole.w>0.) depth=max(depth,0.);
  vec2 near=vec2(u,v)+(own?vec2(-e.x/size.x,e.y/size.y)*clamp(depth-lensRole.w,-.12,.25)*n.z/max(dot(e,n),.25):go*.22),deep=vec2(u,v)+go; float layer=float(k*${$e});
  vec4 g=texture(lensMap,vec3(near,layer+2.)),s=texture(lensMap,vec3(near,layer)),all=vec4(0.); float guide=g.b;
  bool lower=k==0&&v<-.45; vec3 made=colour; // lower: a lamp of its own down in the bumper
  if(size.w<.5&&!lower){ vec4 d=texture(lensMap,vec3(deep,layer+2.)),h=texture(lensMap,vec3(deep,layer+1.)),hg=texture(lensMap,vec3(near,layer+1.)); s=mix(texture(lensMap,vec3(deep,layer)),s,guide);
    vec2 slope=mix(d.rg,g.rg,guide)*2.-1.; vec4 c=mix(h,hg,guide); c.rgb*=c.rgb;
    vec2 w=smoothstep(vec2(-.08),vec2(.10),deep)*smoothstep(vec2(1.08),vec2(.90),deep); float shade=mix(.35+.65*w.x*w.y,1.,guide);
    vec3 m=normalize(n+T*slope.x*1.6+vec3(0.,slope.y*1.6,0.)); lensBack=normalize(X*m.x+Y*m.y+Z*m.z); lensMirror=c.rgb*c.a*shade; colour=c.rgb*(1.-c.a)*shade; }
  else { float shade=exp(-max(depth,0.)*13.); lensBack=rest; lensMirror=k==0?colour*.55*shade:vec3(0.); colour*=k==0?.12*shade:1.; lensRough=.16; float in1=max(made.r,max(made.g,made.b)); vec4 own4=k==1?vec4(vec2(min(1.,.04+2.4*max(0.,made.r-made.g))),vec2(min(1.,.06+1.7*in1))):vec4(min(1.,.45+in1)); s*=mix(own4,vec4(1.),guide);
    if(guide>.004&&!lower){ vec4 c=texture(lensMap,vec3(near,layer+1.)); c.rgb*=c.rgb; vec2 q=g.rg*2.-1.; vec3 m=normalize(n+T*q.x*1.6+vec3(0.,q.y*1.6,0.)); lensBack=normalize(mix(lensBack,X*m.x+Y*m.y+Z*m.z,guide)); lensMirror=mix(lensMirror,c.rgb*c.a,guide); colour=mix(colour,c.rgb*(1.-c.a),guide); lensRough=mix(.16,.06,guide); }
    if(lower) s=vec4(0.,0.,0.,size.w>1.5?.6:0.); }
  if(k==1&&v>1.35) s=vec4(0.,.8,0.,0.); // a brake lamp of its own, high up in the middle
  { float r=run<1.?smoothstep(1.-run-.08,1.-run,u):1.; if(k==1) s.b*=r; else s.a*=r; } // an indicator that runs outwards
  vec4 soft=textureLod(lensMap,vec3(clamp(deep,.05,.95),layer),4.5);
  for(int i=0;i<4;++i){ if(levels[i]<=0.) continue; vec4 q=lensShine[k*4+i]; float power=levels[i]*mix(1.,q.w,NIGHT),I=s[i]; vec3 c=q.rgb;
    lensLit+=power*(c*I+mix(c,vec3(max(c.r,c.b))*vec3(1.,.9,.7),.48)*I*I*I*.8 + c*soft[i]*mix(1.,.38,NIGHT)*(.02+.30*dot(colour+lensMirror,vec3(.5)))); }
  lensLit*=min(1.,6./max(max(lensLit.r,max(lensLit.g,lensLit.b)),1e-3)); } /* sky.js, PRINT: far above white the picture has so few steps left that hues are chance */
`;var xt=(e,i)=>2*(Math.round(127*e)+128*Math.round(127*i)),Ye=`
vec3 coatedEnvironment(vec3 r,float rough,vec3 ground){ // what the surroundings give a glossy surface along the reflected ray r (world), blurred by roughness
  float az=atan(r.z,r.x),soft=.012+rough*.3;
  float rim=.04+.018*sin(az*3.+1.3)+.012*sin(az*7.+.4)+.007*sin(az*17.+2.1)+.004*sin(az*41.+.7)-max(litHigh-2.,0.)*.003; // trees and roofs along the horizon (from higher up they lie lower)
  vec3 sky=skyAt(normalize(vec3(r.x,max(r.y,.02),r.z)),rough*8.)*litOpen;
  vec3 band=mix(vec3(.085,.10,.07),vec3(.15,.155,.15),.5+.5*sin(az*11.+.9))*(.55+.6*litOpen)*(1.-.97*NIGHT);
  return mix(mix(ground,band,smoothstep(-.06-soft,0.,r.y)),sky,smoothstep(rim-soft,rim+soft,r.y)); }
vec3 coatedEnvironment(vec3 r,float rough){ return coatedEnvironment(r,rough,vec3(.075,.075,.07)*(.45+.7*litOpen)*(1.-.97*NIGHT)); }
`,Xe=`
vec3 streetSees(vec3 r,float rough,float up){
  const float AWAY=12.; float flat_=max(length(r.xz),1e-3),lean=r.y/flat_,tall=lean*AWAY,blur=AWAY*(.012+rough*rough*1.7),day=1.-.97*NIGHT;
  vec2 q=litWorld().xz+r.xz*(AWAY/flat_),grow=fwidth(q),w=vec2(dot(q,vec2(.23,.31)),dot(q,vec2(-.41,.19))); float px=max(max(grow.x,grow.y),blur),calm=1.-smoothstep(1.,3.5,px),soft=blur*(1.+min(lean*lean,4.))+2.5*(1.-calm);
  float a=sin(w.x)*sin(w.y*.77+1.3),b=sin(w.x*2.3+w.y*1.1),s=min(1.-litField.a,.93),c=1.-s*s,
    top=AWAY*max(s/sqrt(c)-dot(litField.xz*2.-1.,r.xz/flat_)*.5/max(c*c,.25),.09)*(1.+calm*(.37*a+.19*b)+.07*sin(q.x*2.1+q.y*.6)*sin(q.y*1.9-1.)*(1.-smoothstep(.3,1.2,px)));
  float d=max(up,0.)/max(-r.y,.02)*flat_,k=clamp(1.-d,0.,1.); vec3 road=LIT_GROUND*(.35+.65*litOpen)*(1.-.5*k*k)*day;
  vec3 band=LIT_GROUND*mix(vec3(.26,.31,.22)*(1.+.35*b*calm),vec3(.85,.84,.80),smoothstep(-.1,.7,calm*(b*.6+a*.5))*(1.-smoothstep(2.4-soft,3.+soft,tall)))*(.2+.8*litOpen)*day;
  vec3 sky=skyAt(normalize(vec3(r.x,max(r.y,.02),r.z)),rough*8.)*litOpen;
  return mix(mix(road,band,smoothstep(-.02*AWAY-soft,.012*AWAY+soft*.4,tall)),sky,smoothstep(top-soft,top+soft,tall)); }
`,qe=`
uniform vec4 surfaceRoles;
#ifdef SIGNALS
uniform vec4 signalWhere[SIGNALS]; // role, bits (any of them), side, bits of which none may be on
uniform vec4 signalZone[SIGNALS]; // from, to outwards in; from, to upwards
uniform vec4 signalDay[SIGNALS]; // light by day; w: how many times that by night
/** what a lamp gives off: bits, which are on; at, where in its cluster (x: side and distance from the outer end) */
vec3 signalling(float role,int bits,vec2 at){
  vec3 sum=vec3(0.); float side=sign(at.x),u=abs(at.x)-1.;
  for(int i=0;i<SIGNALS;++i){ vec4 w=signalWhere[i],z=signalZone[i],c=signalDay[i];
    if(w.x==role&&(bits&int(w.y))!=0&&(bits&int(w.w))==0&&(w.z==0.||w.z==side)&&u>=z.x&&u<z.y&&at.y>=z.z&&at.y<z.w) sum+=mix(max(c.rgb,vec3(0.)),abs(c.rgb)*c.w,NIGHT); }
  return sum; }
#endif
#ifdef OWN_LAMPS
uniform vec4 ownTone[OWN_LAMPS]; // light; how far it is lit
uniform vec4 ownFlow[OWN_LAMPS]; // w 1: it runs: its head, how soft, how long (0: it fills); w -1: a car of the street: how far each switch lights it, six bits each
vec3 ownLamp(int i,int bits,float at){
  vec4 c=ownTone[i],f=ownFlow[i]; float on=c.w;
  if(f.w<0.){ ivec4 a=(ivec4(int(f.x))>>ivec4(0,6,12,18))&63,b=(ivec4(int(f.y))>>ivec4(0,6,12,18))&63; float turn=1.-float((bits/256)%32)/31.,brake=1.-float((bits/8192)%32)/31.;
    vec4 p=vec4(a)*vec4(notEqual(ivec4(bits)&ivec4(128,1,2,4),ivec4(0))),q=vec4(b)*vec4(notEqual(ivec4(bits)&ivec4(8,64,16,32),ivec4(0)))*vec4(brake,1.,turn,turn); p=max(p,q); on=max(max(p.x,p.y),max(p.z,p.w))/63.; }
  else if(f.w>0.) on*=(1.-smoothstep(f.x-f.y,f.x,at))*(f.z>0.?smoothstep(f.x-f.z-f.y,f.x-f.z,at):1.);
  return c.rgb*on; }
#endif
#ifdef INSTANCE_MARKING
uniform sampler2D uGlyph;
uniform vec4 labelSize; // the label, a character's cell
uniform vec4 labelAtlas; // characters a row, a cell's share of the atlas, how far the characters stand out
uniform vec4 labelPaper[LABELS]; // the picture's place in the atlas: from, size
uniform vec4 labelInk[LABELS]; // colour, top of the bands
uniform vec4 labelBands[LABELS*3];
float labelRise=0.;
vec4 marking(vec2 uv,vec4 codes){
  int design=clamp(int(codes.w+.5),0,LABELS-1);
  vec2 dx=dFdx(uv),dy=dFdy(uv),at=uv*labelSize.xy;
  vec4 place=labelPaper[design],ink=labelInk[design];
  vec4 paper=textureGrad(uGlyph,place.xy+clamp(uv,0.,1.)*place.zw,dx*place.zw,dy*place.zw);
  vec3 colour=mix(paper.rgb/12.92,pow((paper.rgb+.055)/1.055,vec3(2.4)),step(.04045,paper.rgb));
  vec2 dmx=dx*labelSize.xy,dmy=dy*labelSize.xy;
  float px=max(sqrt(max(dot(dmx,dmx),dot(dmy,dmy))),1e-4),y=at.y-ink.w;
  if(y<0.||y>labelSize.w) return vec4(colour,paper.a);
  for(int i=0;i<3;++i){
    vec4 band=labelBands[design*3+i];
    float column=(at.x-band.x)/max(band.y,1e-3);
    if(band.y<=0.||column<0.||column>=max(1.,band.z)) continue;
    float g=band.w+(band.z==0.?codes[i]:mod(floor(codes[i]/pow(10.,band.z-1.-floor(column))+.001),10.));
    vec2 scale=labelAtlas.yz/labelSize.zw;
    vec2 cell=vec2(mod(g,labelAtlas.x),floor(g/labelAtlas.x)),pos=vec2(fract(column)*band.y,y)*scale;
    vec4 mark=textureGrad(uGlyph,cell*labelAtlas.yz+pos,dmx*scale,dmy*scale);
    float d=(mark.g*255.-128.)/16.;
    labelRise=smoothstep(-.8,.6,d)*labelAtlas.w*(1.-smoothstep(.6,1.6,px));
    return vec4(mix(colour,ink.rgb,mix(clamp(d/px+.5,0.,1.),mark.r,smoothstep(1.5,3.,px))),paper.a);
  }
  return vec4(colour,paper.a);
}
#endif
`,je=`
void lampLevels(int bits,bool rear,float a,out vec4 l,out float run){ bool left=a>0.,turn=left?(bits&16)!=0:(bits&32)!=0; float t=1.-float((bits>>8)&31)/31.,b=1.-float((bits>>13)&31)/31.; run=lensRole.z>.5?t:1.; t=turn?(lensRole.z>.5?1.:t*t):0.;
  l=rear?vec4((bits&1)!=0?1.:0.,(bits&8)!=0?b*b:0.,t,(bits&64)!=0?1.:0.):vec4((bits&129)!=0?1.:0.,(bits&2)!=0?1.:0.,(bits&4)!=0?1.:0.,t); }
`,S=(e,i,a)=>{if(!e.includes(i))throw new Error("three.js shader changed: "+i);return e.replace(i,a)},Ce=".04*(1.+(1.-diffuseColor.a)*(1.-diffuseColor.a))";function gt({label:e,map:i=null,normalMap:a=null,glass:r=!1,through:t=0,film:p=1,shut:s=0,roles:f={},signals:h=[],marking:l,lens:d=null,seams:o=0,wheels:m=!1,own:c=null}){let{tint:y=-1,mask:w=-1,print:z=-1,far:_=1e6,pane:A=-1,clear:G=null}=f,N=G===null?"":`surfaceRole==${G.toFixed(1)}`;if(h.some(n=>!Number.isInteger(n.role)||!(n.bit>0)||n.zone.length!==4||!(n.night>=0)||!(n.day>=0))||![y,w,z,_,t].every(Number.isFinite))throw Error("Invalid surface roles");if(l&&(!l.designs.length||![...l.size,...l.cell,...l.share,l.columns].every(n=>n>0)||l.designs.some(n=>n.bands.length>3||n.bands.some(u=>!(u.width>0)||!Number.isInteger(u.digits)||u.digits<0))))throw Error("Invalid label layout");if(m&&(!l||r))throw Error("Wheels read the picture of the label");if(r&&r!=="far"&&r!=="near")throw Error("Which side of the panes: far or near");let v=new me({color:16777215,roughness:.5,metalness:0,clearcoat:r?0:1,clearcoatRoughness:.05,vertexColors:!0,map:i,normalMap:a,side:r?r==="far"?re:ae:ne});return v.name=e,v.customProgramCacheKey=()=>"coated-instance"+(l?"l"+l.designs.length:"")+(h.length&&!r?"s"+h.length:"")+(i?"m":"")+(a?"n":"")+(r?"g"+(N&&"k"+r[0]):"")+(d?"c":"")+(o?"e"+o:"")+(m?"w":"")+(c?"o"+c.tone.length/4:""),r?(Object.assign(pe(v,{through:1,own:!0,clear:!1}),{polygonOffset:!0,polygonOffsetFactor:1,polygonOffsetUnits:1}),v.userData.layer=ve.glass+(r==="far"?.1:.2)):v.defines={COVER:""},v.onBeforeCompile=n=>{if(r&&(n.defines={...n.defines,INSTANCE_GLASS:t.toFixed(4),INSTANCE_FILM:p.toFixed(2)}),n.uniforms.surfaceRoles={value:new O(y,w,z,_)},h.length&&!r&&(n.defines={...n.defines,SIGNALS:h.length},n.uniforms.signalWhere={value:h.map(g=>new O(g.role,g.bit,g.side??0,g.unless??0))},n.uniforms.signalZone={value:h.map(g=>new O(...g.zone))},n.uniforms.signalDay={value:h.map(g=>g.day>0?new O(...g.colour.map(E=>E*g.day),g.night/g.day):new O(...g.colour.map(E=>-E),g.night))}),c&&(n.defines={...n.defines,OWN_LAMPS:c.tone.length/4},n.uniforms.ownTone={value:c.tone},n.uniforms.ownFlow={value:c.flow}),d&&Object.assign(n.uniforms,_e(d)),l){let{texture:g,size:E,cell:L,columns:I,share:D,rise:W=0,designs:F}=l,b=M=>new O(...M);n.defines={...n.defines,INSTANCE_MARKING:"",LABELS:F.length},n.uniforms.uGlyph={value:g()},n.uniforms.labelSize={value:b([...E,...L])},n.uniforms.labelAtlas={value:b([I,...D,W])},n.uniforms.labelPaper={value:F.map(M=>b(M.paper))},n.uniforms.labelInk={value:F.map(M=>b([...M.ink,M.top]))},n.uniforms.labelBands={value:F.flatMap(M=>[0,1,2].map(Z=>{let H=M.bands[Z];return b(H?[H.x,H.width,H.digits,H.offset??0]:[0,0,0,0])}))}}n.vertexShader=(d?ke:"")+`attribute vec4 look;
attribute vec4 instanceStyle;
attribute vec4 far;
attribute vec2 extra;
attribute vec4 instanceLabel;
attribute vec2 puv;
varying vec2 vPuv;
varying vec4 vLook;
varying vec4 vOpt;
varying vec4 vFar;
varying vec2 vExtra;
varying vec4 vLabel;
varying vec4 vPaint;
`+S(n.vertexShader,"#include <color_vertex>",`vColor=vec4(1.);
#ifdef USE_COLOR
  vColor.rgb*=color.rgb;
#endif
#ifdef USE_COLOR_ALPHA
  vColor.a=color.a; // how much light from all round gets there (baked)${r?"":`
  if(extra.y<1.5){ float ajar=floor(instanceStyle.x*.5+.01),lids=floor(ajar/128.); vColor.a=mix(vColor.a,max(vColor.a,abs(extra.y)),(extra.y<0.?lids:ajar-128.*lids)/127.); } // as far as doors or lids stand open: AJAR`}
#endif
  vPaint=vec4(1.,1.,1.,position.y); // w: m over the ground the car stands on
#ifdef USE_INSTANCING_COLOR
  vPaint.rgb=instanceColor.rgb;
#endif
  vLook=look; vOpt=instanceStyle; vFar=far; vExtra=extra; vLabel=instanceLabel; vPuv=puv;${m?ye:""}${d?Ne:""}`),m&&(n.vertexShader=S(n.vertexShader,"#include <begin_vertex>","#include <begin_vertex>"+we));let u=ge+`
varying vec4 vLook;
varying vec4 vOpt;
varying vec4 vFar;
varying vec2 vExtra;
varying vec4 vLabel;
varying vec2 vPuv;
varying vec4 vPaint;
`+n.fragmentShader;u=S(u,"#include <lights_physical_pars_fragment>",`#include <lights_physical_pars_fragment>
`+Ye+Xe+xe+qe+(m?Ee+ze:"")+(d?Te+je:"")),u=S(u,"#include <map_fragment>",`if(!keepLevel(vOpt.w,1.-mod(floor(vOpt.x+.5),2.))) discard;
  float surfaceRole=floor(vLook.x+.5); vec4 coatTex=vec4(1.,1.,1.,0.); float coatPx=length(fwidth(vViewPosition)),coatMin=sqrt(clamp(coatPx/1.5,0.,.36)),coatFar=max(smoothstep(.03,.12,coatPx),step(surfaceRoles.w,surfaceRole)),coatThin=vExtra.x<0.?1.-min(1.,-vExtra.x/max(coatPx,1e-4)):vExtra.x<.25?1.-smoothstep(.7,2.2,vExtra.x/max(coatPx,1e-4)):0.; /* below nothing: what is seen in a gap so wide. Its share of the pixel is dark, the rest is the paint beside it, which carries the same line (seams): so the line is even whichever of the two a sample hits */ coatFar=max(coatFar,coatThin); // role far (LOD3) is only ever seen from afar
#ifdef USE_MAP
  coatTex=mix(coatTex,texture2D(map,vMapUv),step(.5,vLook.y)); diffuseColor.rgb*=coatTex.rgb;
#endif
  float coatAmount=surfaceRole==surfaceRoles.x?1.:surfaceRole==surfaceRoles.y?coatTex.a:0.;
#ifdef INSTANCE_MARKING
  ${m?`if(vExtra.y>1.5) wheel(surfaceRole,diffuseColor.rgb,coatPx);
  `:""}vec4 label=${m?"onWheel?vec4(1.):":""}marking(vPuv,floor(vLabel+.5)); /* a whole number again: interpolated, 4568 may come as 4567.99 */
  if(surfaceRole==surfaceRoles.z){ if(label.a<.5) discard; diffuseColor.rgb=label.rgb; } else ${m?"if(!onWheel) ":""}labelRise=0.;
#endif
#ifndef INSTANCE_GLASS
  ${m?`if(wheelThere<1.) cover(wheelThere,fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715)))));
  `:""}if(vExtra.x>=0.&&vExtra.x<.25) cover(smoothstep(.15,.5,vExtra.x/max(coatPx,1e-4)),fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715))))); // a strip thinner than a pixel or two takes the colour of what is round it (coatThin): a fainter line, where it broke into dots before. Only what is far thinner still goes
#endif`),u=S(u,"#include <color_fragment>",`#include <color_fragment>
 diffuseColor.rgb=mix(mix(diffuseColor.rgb,diffuseColor.rgb*vPaint.rgb,coatAmount),vFar.rgb+vFar.a*vPaint.rgb,coatFar); coatAmount=mix(coatAmount,vFar.a,coatFar); diffuseColor.a=1.;
${o?`{ vec2 gx=dFdx(vPuv),gy=dFdy(vPuv),px=max(sqrt(gx*gx+gy*gy),1e-5),on=max(min(vPuv+px*.5,${o.toFixed(5)})-max(vPuv-px*.5,-${o.toFixed(5)}),0.)/px; float seam=vLook.y<-.5?1.-min(1.,on.x+on.y):1.; diffuseColor.rgb*=mix(.04,1.,seam); coatAmount*=seam; }
`:""}#ifdef INSTANCE_GLASS
  diffuseColor.rgb+=INSTANCE_GLASS*vOpt.z*(1.-coatAmount); diffuseColor.a=mix(1.-pow(1.-vExtra.y,INSTANCE_FILM),1.,vOpt.z);${N?`
  if(${N}){ ${r==="far"?"discard;":"diffuseColor.a=vExtra.y*(1.-vOpt.z);"} }`:""}
#else
 if(surfaceRole==${A.toFixed(1)}) diffuseColor.rgb-=${s.toFixed(4)}*(1.-coatFar);
#endif
 /* from afar the colour of the surroundings of the point (vFar): windows, pillars and trims finer than a pixel do not glitter */`),u=S(u,"#include <roughnessmap_fragment>",`// coatPx: a pixel's footprint (m). Over a body curved with a radius of about 1.5 m the normal turns by px/1.5 across the pixel: a mirror finer than that glitters as the eye moves (coatMin)
  float roughnessFactor=max(mix(mix(vLook.z,.5,coatThin),mix(.42,.40,vOpt.y),coatAmount),coatMin);${m?" if(onWheel) roughnessFactor=max(wheelRough,coatMin);":""}`),u=S(u,"#include <metalnessmap_fragment>",`float metalnessFactor=mix(vLook.w*(1.-coatThin),vOpt.y*.92,coatAmount);${m?" if(onWheel) metalnessFactor=wheelMetal;":""}`),u=S(u,"#include <normal_fragment_maps>",`#ifdef USE_NORMALMAP_TANGENTSPACE
  { vec3 mapN=texture2D(normalMap,vNormalMapUv).xyz*2.-1.; mapN.xy*=normalScale; normal=normalize(tbn*mix(vec3(0.,0.,1.),mapN,step(.5,vLook.y)*(1.-smoothstep(.006,.03,coatPx))${m?"*(onWheel&&wheelMetal==0.?0.:1.)":""})); } // the bumps of a normal map average out where a pixel covers several of them (they would glitter)
#endif`),l&&(u=S(u,"#include <clearcoat_normal_fragment_begin>",`{ // raised characters: the slope of their edges turns the normal (heights in mm, the view in metres)
    vec3 sx=dFdx(vViewPosition),sy=dFdy(vViewPosition),r1=cross(sy,normal),r2=cross(normal,sx); float det=dot(sx,r1),hx=dFdx(labelRise)*.001,hy=dFdy(labelRise)*.001;
    if(hx!=0.||hy!=0.) normal=normalize(abs(det)*normal+sign(det)*(hx*r1+hy*r2)); }
  #include <clearcoat_normal_fragment_begin>`)),d&&(u=S(u,"#include <clearcoat_normal_fragment_begin>",`#include <clearcoat_normal_fragment_begin>
  if(surfaceRole==lensRole.x||surfaceRole==lensRole.y){ int z=int(vOpt.z+.5); vec4 lv; float run; lampLevels(z,surfaceRole==lensRole.y,vPuv.x,lv,run); lens(surfaceRole,vPuv,lv,run,normalize(vViewPosition),normal,diffuseColor.rgb); clearcoatNormal=lensN; coatAmount=1.; roughnessFactor=.8; metalnessFactor=0.; }`)),u=S(u,"#include <lights_physical_fragment>",S(S(S(de.lights_physical_fragment,"#ifdef USE_CLEARCOAT",`${r?`material.specularColor=material.specularColorBlended=vec3(${Ce});
`:`{ // under a clear coat the paint has no shine of its own: the light passes from varnish to paint, not from air. What is left are the metal flakes. A second, dull shine there lay over every dark car like fog
	float bare=1.-coatAmount; material.specularColor*=bare; material.specularColorBlended=mix(material.specularColor,diffuseColor.rgb,metalnessFactor); material.specularF90=mix(bare,1.,metalnessFactor); }
`}#ifdef USE_CLEARCOAT`),"material.clearcoat = clearcoat;","material.clearcoat = clearcoat*coatAmount;"),"material.clearcoatRoughness = clearcoatRoughness;","material.clearcoatRoughness = max(clearcoatRoughness,coatMin);")),u=S(u,"#include <lights_fragment_maps>",`#if defined( RE_IndirectSpecular )
  { vec3 r=transformNormalByInverseViewMatrix(reflect(-geometryViewDir,geometryNormal),viewMatrix); radiance+=${m?"onWheel?wheelMirrors(r,material.roughness):":""}streetSees(r,material.roughness,vPaint.w);
  #ifdef USE_CLEARCOAT
    vec3 rc=transformNormalByInverseViewMatrix(reflect(-geometryViewDir,geometryClearcoatNormal),viewMatrix); clearcoatRadiance+=streetSees(rc,material.clearcoatRoughness,vPaint.w);
  #endif
    iblIrradiance+=irradiance*.3183; }
#endif`),u=S(u,"#include <aomap_fragment>",`{ float open=mix(vColor.a,1.,vExtra.x<0.?coatThin:0.)${m?"*(onWheel?wheelHouse:1.)":""},nv=saturate(dot(geometryNormal,geometryViewDir)),sun=min(1.,open*1.6);
    reflectedLight.indirectDiffuse*=openDiffuse(open,material.diffuseColor); reflectedLight.indirectSpecular*=openMirror(open,nv,material.roughness); reflectedLight.directDiffuse*=sun; reflectedLight.directSpecular*=sun;
  #ifdef USE_CLEARCOAT
    clearcoatSpecularIndirect*=openMirror(open,saturate(dot(geometryClearcoatNormal,geometryViewDir)),material.clearcoatRoughness); clearcoatSpecularDirect*=sun;
  #endif
  }`);let k=[...new Set(h.map(g=>g.role))].map(g=>`surfaceRole==${g.toFixed(1)}`).join("||")||"false";u=S(u,"#include <emissivemap_fragment>",`#include <emissivemap_fragment>
 
#ifdef SIGNALS
 if(vOpt.z>.5&&(${k})${d?"&&!lensOn":""}) totalEmissiveRadiance+=signalling(surfaceRole,int(vOpt.z+.5),vPuv)*(.3+.7*dot(diffuseColor.rgb,vec3(.333)));
#endif${c?`
 if(surfaceRole<-31.5) totalEmissiveRadiance+=ownLamp(int(-31.5-surfaceRole),int(vOpt.z+.5),vPuv.x)*(.3+.7*dot(diffuseColor.rgb,vec3(.333)));`:""}`),u=S(u,"vec3 outgoingLight = totalDiffuse + totalSpecular + totalEmissiveRadiance;",`vec3 outgoingLight = totalDiffuse + totalSpecular + totalEmissiveRadiance;
#ifdef INSTANCE_GLASS
  { float a=diffuseColor.a,F=${Ce}; F+=(1.-F)*pow(1.-saturate(dot(geometryNormal,geometryViewDir)),5.); ${N?`if(${N}){ F*=1.-vOpt.z; totalSpecular*=1.-vOpt.z; } `:""}outgoingLight=totalDiffuse*a+totalSpecular+totalEmissiveRadiance; diffuseColor.a=min(1.,a+(1.-a)*F); }
#else
  ${d?"if(lensOn) outgoingLight+=lensLit+lensMirror*(1.-.05)*streetSees(transformNormalByInverseViewMatrix(reflect(-normalize(vViewPosition),lensBack),viewMatrix),lensRough,vPaint.w);":""}
  ${d&&l?"{ if(NIGHT>0.&&surfaceRole==surfaceRoles.z&&vCarX.w<0.&&(int(vOpt.z+.5)&1)!=0){ vec2 q=(vPuv-vec2(.5,-.1))*vec2(4.7,1.); q.x=abs(q.x)-1.1; outgoingLight+=diffuseColor.rgb*vec3(1.,.93,.8)*NIGHT*.34*exp(-q.y*1.1)/(1.+dot(q,q)*1.3); } }":""} // two small lamps above the rear plate
#endif`),n.fragmentShader=u},v}export{$e as a,Ue as b,Be as c,ft as d,Ze as e,Ke as f,xt as g,Ye as h,gt as i,x as j,Qe as k,et as l,tt as m,ot as n,at as o,rt as p,Pe as q,nt as r,it as s,lt as t,st as u,Le as v};
