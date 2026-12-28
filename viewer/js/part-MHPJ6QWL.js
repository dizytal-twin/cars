import{A as yr,h as Yt,j as Go,t as xr,u as gr,v as wr}from"./part-6T7SGGOT.js";import{a as I}from"./part-LJP432LP.js";import{a as pt,b as Xt,d as Uo,e as hr,f as mr,g as he,h as pr,p as vr}from"./part-EY4H6OBZ.js";import{$d as G,$f as ur,A as ja,Aa as ut,Ac as Ut,Ad as Re,B as Ee,C as Ka,D as Xa,Dc as _o,Dd as $e,Fa as Ya,Fd as Io,Ga as B,Gc as $o,Ha as be,Hd as U,Pa as P,Pc as Qa,Qa as Za,Sa as Oo,Sd as Be,Ua as ft,Xd as tr,ac as qo,ae as Se,ag as fr,de as A,ed as O,eg as No,eh as mt,fe as Gt,gd as R,gh as Ie,he as or,hg as ht,ig as dr,ke as ar,lg as Kt,md as Ja,mf as Wt,n as Wa,na as J,nd as g,nf as sr,oa as It,oe as rr,of as Vt,pd as _e,pe as nr,pf as jt,q as Va,qa as qe,qd as Bo,sd as ee,t as Oe,td as er,tf as lr,ud as de,uf as cr,v as Bt,va as L,xd as dt,ya as Nt,ze as ir}from"./part-LBC2TK5V.js";import{a as Mi}from"./part-AJJ3ULMT.js";var Er={unit:.00017578125};var br=`vec3 ownLight=vec3(0.); vec3 rods(vec3 x){ const vec3 W=vec3(.2126,.7152,.0722); float cd=coneLight(),y=dot(x,W),m=clamp(.767+.1448*log(max(y*cd,1e-6)),0.,1.); vec3 own=min(ownLight,x); return cd>0.?own+mix(vec3(y-dot(own,W)),x-own,m*m):x; }
`;var Zt="float rowOf(float p,float d,float w){ w=max(w,1e-4); float a=p+.5*(d+w),b=p+.5*(d-w); return clamp((floor(a)*d+min(fract(a),d)-floor(b)*d-min(fract(b),d))/w,0.,1.); }";var Jt=["paint","cloth","velvet","marble","vinyl","carpet","frp","steel","plate","grille","lens"],Rr=e=>Jt.includes(e)?"solid":e,Wo=()=>({uProbe:{value:null},uProbeAt:{value:new g},uProbeLo:{value:new g(0,0,0,6)},uProbeHi:{value:new g},uPrint:{value:null}}),Qt=e=>new Re(e);function Sr(e,t){let o=t.fin,a=e.userData.fin={uFA:{value:new g(...o.a||[0,0,0,0])},uFB:{value:new g(...o.b||[0,0,0,0])},uFC:{value:Qt(o.ink||"#ffffff")},uFD:{value:Qt(o.ink2||"#000000")},uCell:{value:new g(...o.cell||[0,0,1,1])},uFW:{value:new g(...o.w||[0,0,1,0])},uKind:{value:Jt.indexOf(o.k)},uSheen:{value:Qt(o.sheen||"#000000")}};if(o.scatter!==void 0){if(o.k!=="velvet")throw Error("scatter is of velvet, not of "+o.k);a.uFA.value.z=o.scatter}if(o.etched!==void 0){let n=["flower","ring"].indexOf(o.etched)+1;if(o.k!=="steel"||!n)throw Error("Unknown etching "+o.etched+" on "+o.k);a.uFA.value.set(a.uFA.value.x,o.pitch??.04,n,o.rough??2.2),a.uFB.value.x=o.matte??.6}if(o.lines){let n=o.lines;if(o.k!=="glass")throw Error("lines are printed on glass, not on "+o.k);a.uFA.value.set(a.uFA.value.x,n.every,n.share,n.thick??n.share),a.uFB.value.set(...n.plane??[0,0,.001],0),a.uFW.value.set(n.first??0,n.top,n.fade??.1,0)}return o.sheen&&(e.sheen=1,e.sheenColor=Qt(o.sheen),e.sheenRoughness=o.sheenR??.5),o.k==="print"&&(e.flatShading=!0,e.alphaToCoverage=!0),o.k==="shade"&&(Object.assign(e,{transparent:!0,depthWrite:!1,blending:Oe,blendEquation:Bt,blendSrc:ja,blendDst:Ka,polygonOffset:!0,polygonOffsetFactor:-1,polygonOffsetUnits:-4}),e.userData.glass=1,e.userData.order=1),a}var ki=Zt+`
uniform samplerCube uProbe; uniform vec4 uProbeAt,uProbeLo,uProbeHi; uniform sampler2D uPrint; uniform vec4 uFA,uFB,uCell,uFW; uniform vec3 uFC,uFD,uSheen; uniform int uKind;
varying vec3 vVl,vRw0,vRw1,vRw2; float fpx=1e-3,fRough=1.,fMetal=1.,fProbe=0.,fShadeV=1.,fInk=0.; vec3 fBump=vec3(0.),fNl=vec3(0.,1.,0.);
float fh2(vec2 p){ vec3 q=fract(p.xyx*.1031); q+=dot(q,q.yzx+33.33); return fract((q.x+q.y)*q.z); }
float fn2(vec2 p){ vec2 i=floor(p),f=fract(p); f=f*f*(3.-2.*f); return mix(mix(fh2(i),fh2(i+vec2(1,0)),f.x),mix(fh2(i+vec2(0,1)),fh2(i+vec2(1,1)),f.x),f.y); }
vec3 fw3(vec3 n){ vec3 w=pow(abs(n),vec3(4.)); return w/(w.x+w.y+w.z); }
/* dots of radius r on a grid of pitch p, every other row shifted by s of a pitch; a pixel wider than a third of the pitch sees their share instead */
float fDots(vec2 q,float p,float r,float s){ vec2 g=q/p; g.x+=s*mod(floor(g.y),2.); vec2 c=(fract(g)-.5)*p; float a=max(fpx*.6,1e-5); return mix(1.-smoothstep(r-a,r+a,length(c)),3.14159*r*r/(p*p),smoothstep(.3,.75,fpx/p)); }
/* the same dots strewn: k of the way from the even grid to places, sizes and gaps at random. As many of them, and the same mean */
float fStrewn(vec2 q,float p,float r,float k){ vec2 g=q/p,id=floor(g); float h=fh2(id+5.3); vec2 o=(vec2(fh2(id),fh2(id+3.1))-.5)*k*max(0.,1.-3.*r/p); r*=(1.+.8*k*(h-.5))/sqrt(1.+.0533*k*k); float a=max(fpx*.6,1e-5); return mix(1.-smoothstep(r-a,r+a,length((fract(g)-.5-o)*p)),3.14159*r*r/(p*p),smoothstep(.3,.75,fpx/p)); }
/* what is etched into steel, on shifted rows of pitch p: kind 1 flowers of five petals, 2 rings. 0 .. 1; far away its share */
float fEtched(vec2 q,float p,float kind){ vec2 g=q/p; g.x+=.5*mod(floor(g.y),2.); vec2 u=fract(g)-.5; float l=length(u),a=max(fpx*.6/p,1e-4),d=kind<1.5?l-.33*(.7+.3*abs(cos(2.5*atan(u.y,u.x+1e-6)))):abs(l-.27)-.055;
  float m=1.-smoothstep(-a,a,d); if(kind<1.5) m*=smoothstep(.05-a,.05+a,l); return mix(m,kind<1.5?.27:.187,smoothstep(.2,.5,fpx/p)); }
float fSeg(vec2 p,vec2 a,vec2 b){ vec2 pa=p-a,ba=b-a; return length(pa-ba*clamp(dot(pa,ba)/dot(ba,ba),0.,1.)); }
/* little aeroplanes in cells of size c on shifted rows, each turned one of three ways (2025 cars: the moquette of the photographs, drawn anew) */
float fPlanes(vec2 q,float c,float big){ vec2 g=q/c; g.x+=.5*mod(floor(g.y),2.); vec2 id=floor(g),u=fract(g)-.5; float t=floor(fh2(id*1.37+.5)*3.)*2.0944+.5,cs=cos(t),sn=sin(t); u=vec2(cs*u.x-sn*u.y,sn*u.x+cs*u.y)/big;
  float d=min(fSeg(u,vec2(0.,-.36),vec2(0.,.37)),min(min(fSeg(u,vec2(-.33,-.07),vec2(0.,.13)),fSeg(u,vec2(.33,-.07),vec2(0.,.13))),min(fSeg(u,vec2(-.13,-.36),vec2(0.,-.27)),fSeg(u,vec2(.13,-.36),vec2(0.,-.27)))));
  float a=max(fpx*.6/c,1e-4); return mix(1.-smoothstep((big>1.?.030:.055)-a,(big>1.?.030:.055)+a,d),.2,smoothstep(.12,.3,fpx/c)); }
/* round flecks in cells of c: a share of the cells has one; the mean of a fleck's area is .16 of its cell */
float fFleck(vec2 q,float c,float share,float k){ vec2 g=q/c,id=floor(g); vec2 o=vec2(fh2(id+k),fh2(id+k+3.1))-.5; vec2 u=(fract(g)-.5-o*.5)*c; float r=c*.22*(.6+.8*fh2(id+k+7.)),a=max(fpx*.6,1e-5);
  return mix(step(fh2(id+k+11.),share)*(1.-smoothstep(r-a,r+a,length(u))),share*.16,smoothstep(.3,.75,fpx/c)); }
float fTurn=0.;
/* the surroundings along r from p, met at the room's box, from the picture taken at uProbeAt */
// Input is scene-linear radiance, before the stage applies its film curve.
// a: GGX alpha of the surface. The level is the one whose texel is as wide as what the pixel mirrors there: the lobe (2.57 a wide at half its height, narrower across a shallow ray: the root is the mean of
// both ways) and how far the ray turns within the pixel (a thin tube, a far edge), both carried to where the ray ends and seen from where the picture was taken. A texel is 2 / face wide in the middle of a side.
vec3 fProbeAt(vec3 p,vec3 r,float a){
  fTurn=min(max(length(dFdx(r)),length(dFdy(r))),2.);
  p=clamp(p,uProbeLo.xyz+.01,uProbeHi.xyz-.01);
  r=mix(r,vec3(1e-5),lessThan(abs(r),vec3(1e-5)));
  vec3 m=max((uProbeHi.xyz-p)/r,(uProbeLo.xyz-p)/r);
  float t=max(min(m.x,min(m.y,m.z)),0.);
  vec3 d=p+r*t-uProbeAt.xyz; vec2 w=vec2(2.57*a*sqrt(clamp(abs(dot(fNl,r)),.08,1.)),fTurn)*.5*exp2(uProbeLo.w)*t/max(length(d),.01);
  return (textureLod(uProbe,d,min(.5*log2(1.+dot(w,w)),uProbeLo.w)).rgb*PROBE_GAIN+PROBE_LAMPS)*PROBE_LEVEL;
}
`;function zr(e,t,o,a,n=!1){Object.assign(e.uniforms,a,o.userData.fin);let s=e.vertexShader,r=e.fragmentShader;s=s.replace("#include <common>",`#include <common>
varying vec3 vVl,vRw0,vRw1,vRw2;`).replace("vW=(modelMatrix*wq).xyz;",`vW=(modelMatrix*wq).xyz; { mat3 R=mat3(modelMatrix);
      #ifdef USE_BATCHING
      R=R*mat3(batchingMatrix);
      #endif
      vRw0=R[0]; vRw1=R[1]; vRw2=R[2]; vVl=transpose(R)*(vW-cameraPosition); }`),r=r.replace("//finish",`#define PROBE_LEVEL ${n?"ROOM_LEVEL":"1."}
#define PROBE_GAIN ${n?"roomGain()":"1."}
#define PROBE_LAMPS ${n?"lampGloss(p,r,fNl,a,fTurn)":"0."}
`+ki);let l={cloth:`{ vec3 w=fw3(n); float d=uFA.w<.5?w.x*fDots(q.zy,uFA.x,uFA.y,uFA.z)+w.y*fDots(q.xz,uFA.x,uFA.y,uFA.z)+w.z*fDots(q.xy,uFA.x,uFA.y,uFA.z):w.x*fPlanes(q.zy,uFA.x,uFA.w>1.5?1.45:1.)+w.y*fPlanes(q.xz,uFA.x,uFA.w>1.5?1.45:1.)+w.z*fPlanes(q.xy,uFA.x,uFA.w>1.5?1.45:1.);
      float pile=(fn2((w.x>.5?q.zy:w.y>.5?q.xz:q.xy)*vec2(260.,60.))-.5)*(1.-smoothstep(.0015,.006,fpx)); diffuseColor.rgb=mix(diffuseColor.rgb,uFC,d)*(1.+uFB.x*pile)*(1.+.06*(fn2(q.xy*5.3+q.z)-.5)); }`,velvet:`{ vec3 w=fw3(n); float d=w.x*fStrewn(q.zy,uFA.x,uFA.y,uFA.z)+w.y*fStrewn(q.xz,uFA.x,uFA.y,uFA.z)+w.z*fStrewn(q.xy,uFA.x,uFA.y,uFA.z);
      float up=smoothstep(.45,.75,n.y),u=(fract(mod(q.x-uFW.y,uFW.z)/uFW.x)-.5)*2.,v=mix((q.y-1.80)/.19,(abs(q.z)-1.10)/.17,up),h=fn2(vec2(q.x*7.+q.y*3.,(q.y+q.z)*6.)),s=fh2(vec2(floor(mod(q.x-uFW.y,uFW.z)/uFW.x)+9.*floor((q.x-uFW.y)/uFW.z),up*7.+sign(q.z)));
      float g=fn2(vec2(q.x*31.,(q.y+q.z)*6.)),t=v+.1,e=mix(sqrt(3.4*u*u*u*u+1.3*t*t*t*t),1.7*u*u+2.2*v*v,up);
      float rub=uFW.w*exp(-e*mix(e*1.25,1.25,up))*(.72+.34*h+.22*g)*mix(.65,1.,s)*mix(1.,.5,up);
      float pile=(fn2((up>.5?q.xz:q.xy)*vec2(240.,120.))-.5)*(1.-smoothstep(.0012,.005,fpx));
      diffuseColor.rgb=mix(mix(diffuseColor.rgb,uFD*mix(1.,.8,up),rub*.62),uFC,d*mix(.75,.5,rub))*(1.+uFB.x*pile)*(1.+.25*(fn2(q.xz*3.1+q.y*4.)-.5)); }`,marble:`{ vec2 p=q.xz; p.y+=.05*fn2(p*vec2(1.3,3.)); float far=smoothstep(.002,.012,fpx),a=fn2(vec2(p.x*13.,p.y*95.)+7.),b=fn2(vec2(p.x*41.,p.y*210.)+31.),c=fn2(p*vec2(1.9,3.7)+3.);
      float vein=smoothstep(.70,.82,a*.7+b*.3)*smoothstep(.35,.8,c)*(1.-far*.6),pit=smoothstep(.70,.78,fn2(p*vec2(23.,70.)+11.))*.35*(1.-far);
      diffuseColor.rgb=mix(mix(diffuseColor.rgb*(1.+.07*(fn2(p*vec2(1.7,4.))-.5)),uFC,mix(vein,.03,far)*uFA.z),uFD,pit*uFA.w);
      vec2 g=vec2(abs(fract(q.x/uFA.x)-.5)*uFA.x,abs(abs(q.z)-uFA.y)); g.x=uFA.x*.5-g.x; float e=max(fpx*.7,.0008),joint=max(1.-smoothstep(.0008,.0008+e,g.x),1.-smoothstep(.0008,.0008+e,g.y))*min(1.,.0016/e); diffuseColor.rgb*=1.-.45*joint;
      fRough=mix(.94,1.06,fn2(p*vec2(23.,31.)+3.)); }`,vinyl:`{ vec2 p=q.xz; float L=fFleck(p,uFA.x,uFA.y,1.),D=fFleck(p,uFA.x*.8,uFA.z,17.); diffuseColor.rgb=mix(mix(diffuseColor.rgb*(1.+uFA.w*(fn2(p*2.1)-.5)),uFC,L),uFD,D*(1.-L));
      fRough=mix(.94,1.06,fn2(p*27.+3.))*mix(uFB.x,1.,smoothstep(.25,.75,abs(q.z))); }`,carpet:"{ vec2 p=q.xz; float a=1.-smoothstep(.002,.008,fpx); diffuseColor.rgb*=1.+uFA.x*((fn2(p*420.)-.5)*a+.5*(fn2(p*37.)-.5)); fRough=1.; }",frp:"{ diffuseColor.rgb*=1.+.025*(fn2(q.xy*1.3+q.z*.7)-.5); float a=(1.-smoothstep(.0008,.003,fpx))*uFA.x; vec3 e=vec3(fn2(q.zy*190.+q.x*31.),fn2(q.xz*190.+q.y*31.),fn2(q.xy*190.+q.z*31.))-.5; fBump=(e-n*dot(e,n))*a; /* orange peel: small waves of the gel coat, along the surface */ }",steel:`{ vec3 a=abs(n); vec3 ax=a.x<a.y&&a.x<a.z?vec3(1.,0.,0.):a.y<a.z?vec3(0.,1.,0.):vec3(0.,0.,1.); /* the long axis of a bar: the one the normal turns away from */ vec3 c=q*mix(vec3(900.),vec3(3.),ax);
      float h=fn2(c.xy+c.z*1.7)*.6+fn2(c.yz*2.3+c.x)*.4,o=1.-smoothstep(.0006,.004,fpx); fRough=1.+uFA.x*(h-.5)*2.*o; diffuseColor.rgb*=1.+.08*(h-.5)*o;
      if(uFA.z>.5){ vec2 e=a.x>a.y&&a.x>a.z?q.zy:a.y>a.z?q.xz:q.xy; float k=fEtched(e,uFA.y,uFA.z); fRough*=mix(1.,uFA.w,k); fMetal=1.-uFB.x*k; } /* etching takes the polish away and leaves the metal's colour: what is no longer mirrored is scattered in that colour */ }`,paint:"{ diffuseColor.rgb*=1.+.02*(fn2(q.xy*2.7+q.z)-.5); }",plate:`{ vec2 p=q.xz/uFA.x,id=floor(p),u=fract(p)-.5; float t=mod(id.x+id.y,2.)<.5?.7854:-.7854; u=vec2(cos(t)*u.x-sin(t)*u.y,sin(t)*u.x+cos(t)*u.y); float d=fSeg(u,vec2(-.28,0.),vec2(.28,0.)),a=max(fpx/uFA.x*.6,1e-4),r=mix(1.-smoothstep(.1-a,.1+a,d),.12,smoothstep(.15,.4,fpx/uFA.x));
      diffuseColor.rgb*=mix(.88,1.18,r); fRough=mix(1.,.6,r); }`,grille:"{ vec3 w=fw3(n); float d=w.x*fDots(q.zy,uFA.x,uFA.y,.5)+w.y*fDots(q.xz,uFA.x,uFA.y,.5)+w.z*fDots(q.xy,uFA.x,uFA.y,.5); diffuseColor.rgb=mix(diffuseColor.rgb,uFC,d); }",print:"{ vec2 uv=clamp(vO.xy/vO.z*(1.+uFA.xy)+.5,0.,1.); /* uFA.xy: how much wider and higher the surface is than the picture on it, 0 as long as nothing is told; what is left over is the colour of the picture's edge */ vec4 t=texture(uPrint,mix(uCell.xy,uCell.zw,uv)); diffuseColor*=t; totalEmissiveRadiance*=t.rgb; cover(diffuseColor.a,.5); /* the clear parts of a picture: without this every print stood on a pale plate (light.js writes what is covered, not alpha) */ }",shade:"{ fShadeV=clamp(vO.x/vO.z,0.,1.); /* the share of light the seat above leaves to the floor, worked out for every point of the grid (bits.js shadeUnder) */ }",glass:`if(uFA.y>0.){ float z=abs(q.z),w=length(vec2(dFdx(q.z),dFdy(q.z))),e=max(fpx*.6/uFB.z,1e-4); vec2 u=(vec2(z,q.y)-uFB.xy)/uFB.z; u.x=abs(u.x);
      float d=min(min(fSeg(u,vec2(0.,-.36),vec2(0.,.37))-.052,fSeg(u,vec2(0.,.10),vec2(.36,-.13))-mix(.075,.03,clamp(u.x/.36,0.,1.))),fSeg(u,vec2(0.,-.28),vec2(.15,-.38))-.032);
      fInk=rowOf((z-uFW.x)/uFA.y,mix(uFA.z,uFA.w,1.-smoothstep(-e,e,d)),w/uFA.y)*smoothstep(uFW.y,uFW.y-uFW.z,q.y); float k=mix(diffuseColor.a*GLASS_HAZE,1.,fInk); diffuseColor.rgb=mix(diffuseColor.rgb,uFC,fInk/max(k,1e-5)); /* its share of what the pane scatters, k below */ }`,pane:""},i=t==="solid"?Jt.map((c,u)=>l[c]&&`if(uKind==${u}) ${l[c]}`).filter(Boolean).join(`
    else `):l[t];if(typeof i!="string")throw Error("Unknown inlay "+t);r=r.replace("#include <color_fragment>",`#include <color_fragment>
      fpx=max(length(dFdx(vL)),length(dFdy(vL))); { vec3 q=vL,n=normalize(vO); ${i} }`).replace("#include <roughnessmap_fragment>",`#include <roughnessmap_fragment>
 roughnessFactor=clamp(roughnessFactor*fRough,.03,1.);`).replace("#include <metalnessmap_fragment>",`#include <metalnessmap_fragment>
 metalnessFactor*=fMetal;`).replace("#include <normal_fragment_maps>",`#include <normal_fragment_maps>
      { mat3 R=mat3(vRw0,vRw1,vRw2); if(dot(fBump,fBump)>0.) normal=normalize(normal+(viewMatrix*vec4(R*fBump,0.)).xyz); fNl=normalize(transpose(R)*inverseTransformDirection(normal,viewMatrix)); }`).replace("#include <lights_fragment_end>",`#if defined( RE_IndirectSpecular )
      if(uProbeAt.w>0.){ radiance=fProbeAt(vL,reflect(normalize(vVl),fNl),material.roughness*material.roughness); fProbe=1.; ${n?"roomLit(vL,fNl); radiance*=min(1.,fRoomMean*2.2);":""} }
      #endif
      #include <lights_fragment_end>`).replaceAll("roomLight(vL,normalize(vO)*faceDirection)","roomLight(vL,fNl)"),t==="solid"&&(r=r.replace("#include <lights_fragment_end>",`#include <lights_fragment_end>
 if(uKind==${Jt.indexOf("lens")}) totalEmissiveRadiance*=uFA.y*mix(uFA.x,1.,pow(clamp(dot(normal,normalize(vViewPosition)),0.,1.),.7))*(.93+.07*fn2(vL.xz*vec2(1.3,9.)))`+(n?"*mix(1.,lampEnds(vL.x,0.),.55)*lampAcross(abs(vL.z))*mix(vec3(1.02,1.,.93),vec3(.95,.99,1.05),fh2(vec2(floor((vL.x-uLampX.x)/uLampX.z),sign(vL.z))))":"")+";")),t==="pane"&&(r=r.replace("#include <opaque_fragment>","{ vec3 V=normalize(vVl); float c=clamp(-dot(V,fNl),0.,1.),F=uFA.x+(1.-uFA.x)*pow(1.-c,5.); gl_FragColor=uProbeAt.w>0.?vec4(F*fProbeAt(vL,reflect(V,fNl),0.),F):vec4(0.); }")),t==="glass"&&(r=r.replace("#include <opaque_fragment>",`if(uProbeAt.w>0.){ vec3 V=normalize(vVl); float c=clamp(-dot(V,fNl),0.,1.),F=uFA.x+(1.-uFA.x)*pow(1.-c,5.),a=mix(diffuseColor.a,1.,fInk); vec3 body=reflectedLight.directDiffuse+reflectedLight.indirectDiffuse;
      gl_FragColor=vec4(F*fProbeAt(vL,reflect(V,fNl),material.roughness*material.roughness)+(1.-F)*mix(diffuseColor.a*GLASS_HAZE,1.,fInk)*body,F+(1.-F)*a); } else {
      outgoingLight-=totalDiffuse*(1.-mix(diffuseColor.a*GLASS_HAZE,1.,fInk)); diffuseColor.a=mix(diffuseColor.a,1.,fInk);
      #include <opaque_fragment>
      }`)),(t==="pane"||t==="glass")&&(r=r.replace("#include <tonemapping_fragment>",`if(uProbeAt.w>0.&&abs(vL.z-vVl.z)>max(abs(uProbeLo.z),abs(uProbeHi.z))+.1) gl_FragColor.rgb*=.3; /* what a train's tinted window lets through */
#include <tonemapping_fragment>`)),t==="shade"&&(r=r.replace("#include <dithering_fragment>",`#include <dithering_fragment>
 gl_FragColor=vec4(vec3(fShadeV),1.);`)),e.vertexShader=s,e.fragmentShader=r}var Vo="float placeFall(vec3 to,vec3 n){ float l=length(to),r=min(1.,l),q=.5+.5*dot(to,n)/max(l,1e-4),e=1.+2.*r,a=(1.-r)/(1.+r); return a+(1.-a)*(e+1.)*pow(max(q,0.),e); }";var Ml=Object.freeze({tone:[0,0,0],to:[0,0,0],share:0});var kl=`
${Vo}
uniform vec4 uPlace; uniform vec3 uPlaceTo;
#ifdef PLACED_COPIES
varying vec4 vPlace; varying vec3 vPlaceTo;
#define PLACE vPlace
#define PLACE_TO vPlaceTo
#else
#define PLACE uPlace
#define PLACE_TO uPlaceTo
#endif
vec3 placedLight(PhysicalMaterial m,vec3 n,vec3 eye,vec3 own){ vec3 world=normalize((vec4(n,0.)*viewMatrix).xyz); float l=length(PLACE_TO),facing=saturate(dot(n,eye));
  vec3 white=PLACE.rgb*placeFall(PLACE_TO,world),f0=m.specularColorBlended;
  // what it mirrors: the room, a third as bright as a white surface in it (as lamp-field.js), and the side the light comes from
  vec3 seen=(f0+(max(vec3(1.-m.roughness),f0)-f0)*pow(1.-facing,5.))*m.specularF90*PLACE.rgb*.33;
  if(l>.01){ vec3 L=normalize((viewMatrix*vec4(PLACE_TO/l,0.)).xyz); m.roughness=max(m.roughness,.3); seen+=12.566*min(l,1.)*PLACE.rgb*saturate(dot(n,L))*BRDF_GGX(L,eye,n,m); }
  return own+m.diffuseContribution*white+seen; }
`;var Tr=1e5,Lr=new g(0,0,-Tr,3),Hi=new g(0,0,Tr,3),Ci=6,jo=[1.1,-.32,.316],Ko=30;var Xo=`
float mouthOut(vec4 v,vec3 p) { return dot(v.xyz,vec3(p.xz,1.)); }
float mouthLeft(float u) { return u>${Ko}.?0.:1./(1.+u*(${jo[0]}+u*(${jo[1]}+u*${jo[2]}))); }
float roomDay(vec4 a,vec4 b,vec3 p) { vec2 u=max(-vec2(mouthOut(a,p)/a.w,mouthOut(b,p)/b.w),0.),k=.25+.75*exp(-1.5*u); return max(mouthLeft(u.x)*k.x,mouthLeft(u.y)*k.y); }`,Ar=`
uniform vec3 uOpenSky;
${Xo}
float fieldDay(vec3 p) { return clamp(.5+max(mouthOut(uDay[0],p),mouthOut(uDay[1],p))/${Ci}.,0.,1.); } // 0 under ground .. 1 under the sky
// what comes in at a mouth: on a white surface at p facing n, and what a smooth one (roughness squared a; 0: none) mirrors of the bright opening along r
void mouthLight(vec4 v,vec3 p,vec3 n,vec3 r,float a,inout float white,inout float shine) {
  float u=-mouthOut(v,p)/v.w; if (u>${Ko}.||u<-${Ko}.) return; u=max(u,0.);
  float c=dot(n.xz,v.xy),left=mouthLeft(u),straight=.54+.38/(1.+.9*u*u); // the rest has been thrown on by the walls and comes from all sides
  // a floor and a wall see the opening from its rim, a face turned to it sees all of it, one turned away nothing. Its upper half is sky, the lower one ground
  white+=.5*left*(straight*((1.-abs(c))*(.72+.38*n.y)+max(c,0.)*(1.44+.54*u))+1.-straight);
  float to=dot(r.xz,v.xy); if (a<=0.||to<=0.) return;
  float aside=u*sqrt(max(1.-to*to,0.))/to; shine+=.6*(1.-a)*step(.001,u)*(1.-smoothstep(.45,.45+1.1*a+.35,aside));
}
void fieldSky(vec3 p,vec3 n,vec3 r,float a,out vec3 white,out vec3 shine) { float w=0.,s=0.; mouthLight(uDay[0],p,n,r,a,w,s); mouthLight(uDay[1],p,n,r,a,w,s); white=w*uOpenSky; shine=s*uOpenSky; }
`;var Fr=`${Vo}
uniform highp sampler3D uRoom; uniform float uRoomLevel; uniform vec4 uRoomLo; uniform vec3 uRoomSpan,uRoomN; float fRoomMean=1.; vec3 fRoomTint=vec3(1.);
#ifdef ROOM_TWO
uniform highp sampler3D uRoomBright; uniform vec4 uRoomBrightN; uniform vec4 uRoomSun; uniform vec4 uRoomDay[2];
#ifndef FIELD_SKY
${Xo}
#endif
#endif
/* irradiance / pi at p facing n: Geomerics' reading of the mean radiance R0 and the vector R1 / R0. The place is moved off the surface by half a probe, so that probes behind a wall do not count */
float roomLit(vec3 p,vec3 n){ vec3 s=clamp((p+n*.045-uRoomLo.xyz)/uRoomSpan,0.,1.),g=(s*(uRoomN-1.)+.5)/uRoomN; float R=0.; vec3 v=vec3(0.);
#ifdef ROOM_TWO
  float day=roomDay(uRoomDay[0],uRoomDay[1],vW); /* wholly in the tunnel or wholly in the day one set is read. The means are added, and the vectors with their means as weights: what a grid baked with both lights would hold */
  if(day<1.){ vec4 t=textureLod(uRoom,g,0.); R=t.r*t.r*uRoomLo.w*(1.-day); v=R*(t.gba*2.-1.); }
  if(day>0.){ vec4 t=textureLod(uRoomBright,(s*(uRoomBrightN.xyz-1.)+.5)/uRoomBrightN.xyz,0.); float B=t.r*t.r*uRoomSun.w*day; v+=B*(t.gba*2.-1.); R+=B; fRoomTint=mix(vec3(1.),uRoomSun.rgb,B/max(R,1e-6)); }
  v/=max(R,1e-6);
#else
  vec4 t=texture(uRoom,g); R=t.r*t.r*uRoomLo.w; v=t.gba*2.-1.;
#endif
  fRoomMean=R; return R*placeFall(v,n); }
/* the picture was taken by the light of the lamps; by day the room it shows is brighter, by one factor for the whole room (daylit below). The windows themselves are not in it */
vec3 roomGain(){
#ifdef ROOM_TWO
  float day=roomDay(uRoomDay[0],uRoomDay[1],vW); return mix(vec3(1.),uRoomBrightN.w*uRoomSun.rgb,day);
#else
  return vec3(1.);
#endif
}
/* the lamps: a strip of covers on each side, inner edge uLampZ.xy and outer edge uLampZ.zw as (z, y), from x to y of uLampX, each uLampX.z long, uLampX.w bright. A cover is darker towards its ends and, the tubes standing in its middle, towards its edges */
uniform vec4 uLampZ,uLampX;
float lampEnds(float x,float blur){ float u=fract((x-uLampX.x)/uLampX.z); return mix(mix(.12,1.,smoothstep(0.,.17,min(u,1.-u)*uLampX.z)),.9,smoothstep(.1,.6,blur)); }
float lampAcross(float z){ float v=abs(2.*(z-uLampZ.x)/(uLampZ.z-uLampZ.x)-1.); return 1.-.55*v*v*v; }
float lampBand(float v,float a,float b,float w){ return smoothstep(a-w,a+w,v)-smoothstep(b-w,b+w,v); }
/* what a mirror at p sees of them along r: where the ray meets the strip, its edges softened by the width of the reflected lobe there (a: GGX alpha). At a shallow angle to the surface (n) the lobe
   is drawn out along the ray and narrow across it. The picture of the room holds no lamps, so they are sharp and in their right place wherever one stands */
float lampsAt(vec3 p,vec3 r,vec3 n,float a){ float sum=0.,up=clamp(abs(dot(n,r)),.08,1.),m=(uLampZ.w-uLampZ.y)/(uLampZ.z-uLampZ.x); vec2 d=abs(r.xz)/max(length(r.xz),1e-4);
  for(int i=0;i<2;i++){ float s=float(i)*2.-1.,z=p.z*s,den=r.y-m*r.z*s; if(den<.015) continue; float t=(uLampZ.y+m*(z-uLampZ.x)-p.y)/den; if(t<.01) continue;
    float l=2.*a*t,x=p.x+r.x*t,wx=.004+length(vec2(d.x/up,d.y*up))*l,wz=.004+length(vec2(d.y/up,d.x*up))*l; z+=r.z*s*t; sum+=.65*(.35*lampBand(z,uLampZ.x,uLampZ.z,wz)+lampBand(z,uLampZ.x+.045,uLampZ.z-.045,wz+.02))*lampBand(x,uLampX.x,uLampX.y,wx)*lampEnds(x,wx); }
  return sum*uLampX.w; }
/* a waxed floor or a gel coat mirrors in two lobes, a clear one and a haze around it (Barla et al. 2018): so does the long tail of GGX, which the strip's soft edge leaves out.
   turn: how far r turns within the pixel, a lobe of its own (lampsAt softens by 2 a to each side) */
float lampGloss(vec3 p,vec3 r,vec3 n,float a,float turn){ vec2 w=sqrt(vec2(a*.55,min(1.,a*2.4))*vec2(a*.55,min(1.,a*2.4))+turn*turn/16.); return .62*lampsAt(p,r,n,w.x)+.38*lampsAt(p,r,n,w.y); }
`;var vt=3.6/Math.PI;var Mr=`
const float TUBE_REACH=${60 .toFixed(1)};
void tubeLight(vec4 P,vec4 A,vec4 F,vec3 p,vec3 n,inout float e) {
  vec3 L=P.xyz-p; float t=dot(L,A.xyz),off=max(0.,abs(t)-A.w); vec3 Q=L-t*A.xyz;
  float q2=dot(Q,Q),near=sqrt(q2+off*off);
  if (near>TUBE_REACH) return;
  float fade=smoothstep(TUBE_REACH,TUBE_REACH*.75,near),r2=max(q2,.0025),a=t-A.w,b=t+A.w,c=dot(n,A.xyz),d=dot(n,Q);
  if (c>1e-4) a=max(a,-d/c); else if (c<-1e-4) b=min(b,-d/c); // only the part in front of the surface
  float qa=inversesqrt(r2+a*a),qb=inversesqrt(r2+b*b),r=sqrt(r2),g=a<b?${.1.toFixed(4)}*(d/r2*(b*qb-a*qa)+c*(qa-qb))+${vt.toFixed(4)}*(d/(2.*r2)*(r*(b*qb*qb-a*qa*qa)+atan(r*(b-a),r2+a*b))+c*r*.5*(qa*qa-qb*qb)):0.;
  e+=fade*(F.w*exp(-near/${10 .toFixed(1)})+P.w*(${.25}+${.75}*max(0.,-dot(Q,F.xyz)*inversesqrt(r2)))*max(0.,g));
}`;var eo=[1.4,2.8],Zo=[3,6],kr=1.5,Hr=12,Cr=60;var Ul=128;var Or=`
uniform mediump sampler3D uBaked;
vec3 bakedLight(vec4 B,vec4 D,vec4 H,vec3 p,vec3 n) {
  vec3 q=p-B.xyz,size=vec3(textureSize(uBaked,0)); q=vec3(dot(q.xz,D.xy),q.y,q.z*D.x-q.x*D.y); n=vec3(dot(n.xz,D.xy),n.y,n.z*D.x-n.x*D.y);
  vec3 at=vec3(clamp(q.xz/${kr.toFixed(2)},vec2(0.),D.zw-1.),B.w+clamp(q.y/${kr.toFixed(2)},0.,H.x-1.))+.5;
  vec4 a=texture(uBaked,at/size); at.z+=H.x; vec4 b=texture(uBaked,at/size);
  return vec3(dot(n*n,mix(b.xyz,a.xyz,step(0.,n))),b.w,
    smoothstep(${(Cr-Hr).toFixed(1)},${Cr.toFixed(1)},q.x)*(1.-smoothstep(H.y,H.y+${Hr.toFixed(1)},q.x)));
}`;var Ne=64,to;function Di(){if(to)return to;let e=new Uint8Array(Ne**3*4),t=625341585;for(let o=0;o<e.length;o++)t^=t<<13,t^=t>>>17,t^=t<<5,e[o]=t>>>24;return to=Object.assign(new ee(e,Ne,Ne,Ne),{format:P,type:ut,minFilter:Nt,magFilter:L,generateMipmaps:!0,wrapS:J,wrapT:J,wrapR:J,needsUpdate:!0}),to}var oo=e=>e?(e.grain?1:0)+(e.stain?2:0)+(e.dust?4:0)+(e.rib?8:0):0,te=e=>({uWear:{value:Di()},uWorn:{value:new g(e.grain??0,1/(Ne*(e.size??.003)),e.stain??0,e.dust??0)},...e.rib&&{uRib:{value:e.rib}}}),xt=(e=null)=>{let t=(o,a,n)=>e===null?`if (${a}>0.) {${n}}`:e&o?`{${n}}`:"";return`
uniform highp sampler3D uWear; uniform vec4 uWorn;${e&8?" uniform float uRib;":""}
float wearLevel(vec3 x,vec3 y) { return .5*log2(max(max(dot(x,x),dot(y,y)),1e-12))+${Math.log2(Ne).toFixed(1)}; }
vec4 wearAt(vec3 q,float level) { return textureLod(uWear,q,level); }
void worn(inout vec3 col,inout float rough,vec3 p,inout vec3 n) {
  vec3 X=dFdx(p),Y=dFdy(p); float metre=wearLevel(X,Y);
  ${e&8?`if (abs(n.y)<.5) { // upright folds: the flanks turn away and the bottoms get less light; folds finer than a pixel are read as their mean
    vec3 side=normalize(vec3(n.z,0.,-n.x)); float s=dot(p,side)/uRib,wide=fwidth(s),clear=1.-smoothstep(.09,.3,wide),t=fract(s)-.5;
    float deep=smoothstep(.12,.30,abs(t)),flank=sign(t)*smoothstep(.08,.16,abs(t))*(1.-smoothstep(.24,.32,abs(t)));
    n=normalize(n-side*flank*.45*clear); col*=mix(.93,mix(1.,.84,deep),clear);
    float sheet=abs(fract(s/72.)-.5)*72.; col*=1.-.55*smoothstep(.5+wide,.0,sheet)*min(1.,.5/max(wide,.001)); // where two sheets meet
  }`:""}
  ${t(1,"uWorn.x",` // two sizes of crystal, turned against each other so that the block is not seen to repeat; the dark ones are rarer and darker
    vec3 q=p*uWorn.y; float level=metre+log2(uWorn.y); vec4 a=wearAt(q,level),b=wearAt(vec3(.8*q.x-.6*q.z,q.y+.37,.6*q.x+.8*q.z)*.41,level-1.286);
    float g=(a.r-.5)+(b.g-.5)*1.1-1.5*(max(b.b-.72,0.)-.0392)+.5*(max(a.a-.8,0.)-.02);
    col*=max(.15,1.+uWorn.x*g); rough=clamp(rough*(1.+.35*uWorn.x*(b.a-.5)),.04,1.);
  `)}
  ${t(2,"uWorn.z",` // clouds, runs from above, blotches: the sizes of detailed.js
    const vec3 A=vec3(.16,.5,.5)/64.,B=vec3(2.1,.22,2.1)/64.;
    float a=wearAt(p*A+.13,wearLevel(X*A,Y*A)).r,b=wearAt(p*B+.41,wearLevel(X*B,Y*B)).g,c=wearAt(p*6./64.,metre-3.415).b;
    col*=mix(1.,.62+.46*a+.18*c-.26*smoothstep(.55,.95,b),uWorn.z);
  `)}
  ${t(4,"uWorn.w",`
    float d=wearAt(p*9./64.,metre-2.83).r*.5+wearAt(p*31./64.,metre-1.046).g*.5; col=mix(col,vec3(.30,.20,.125),clamp(.18+.55*d*max(n.y,0.),0.,1.)*uWorn.w);
  `)}
}
`};var Pi=(e,t,o)=>`vec2 one = fwidth( ${t} ) * vec2( textureSize( ${e}, 0 ) ); float soft = min( .5, .5 * max( one.x, one.y ) / ( 2. * ${o} ) ), ink = smoothstep( .5 - soft, .5 + soft, texture2D( ${e}, ${t} ).r );`,Qo={declare:`attribute vec2 word; varying vec2 vWord;
`,place:`
 vWord=word;`},qr=`
varying vec2 vWord; uniform sampler2D uWords; uniform float uWordSpread; float inked() { ${Pi("uWords","vWord","uWordSpread")} return ink; }
`,_r=({sheet:e,spread:t})=>({uWords:{value:e},uWordSpread:{value:t}});var ao=e=>({uDots:{value:new R(...e)}}),Ue={declare:`attribute vec2 cells; varying vec2 vCells;
`,place:`
 vCells=cells;`},ro=`
varying vec2 vCells; uniform vec3 uDots;
float dotted() {
  vec2 fine=fwidth(vCells)*uDots.xy; float wide=max(max(fine.x,fine.y),1e-6),cell=min(uDots.x,uDots.y);
  float near=clamp(.5-(length((fract(vCells)-.5)*uDots.xy)-uDots.z)/wide,0.,1.);
  return mix(near,3.14159*uDots.z*uDots.z/(uDots.x*uDots.y),smoothstep(.35,.9,wide/cell));
}
`;var no=10,$r=(e,t)=>({...te({}),uSheetA:{value:t[0]},uSheetB:{value:t[1]},uFace:{value:new g(e.layer,1/e.width,e.bump??1,e.tone??1)},uSoil:{value:new R(e.low??0,e.leak??0,e.rust??0)}}),Jo={declare:`attribute vec4 lay; attribute vec2 way; varying vec4 vLay; varying vec2 vWay;
`,place:`
  vLay=lay; vWay=(mat3(modelMatrix)*vec3(way.x,0.,way.y)).xz; // what is baked in its own axes is laid along where it stands
  #ifdef USE_INSTANCING
  { vec3 d=mat3(instanceMatrix)*transformed; vLay.xyz+=vec3(dot(d.xz,way),d.y,dot(d.xz,vec2(-way.y,way.x))); }
  #endif`},Br=`
varying vec4 vLay; varying vec2 vWay; uniform highp sampler2DArray uSheetA,uSheetB; uniform highp sampler3D uWear; uniform vec4 uFace; uniform vec3 uSoil;
float marks(vec3 p) { return texture(uWear,p/64.).r*.5+texture(uWear,p*2.3/64.+.31).g*.3+texture(uWear,p*5.1/64.+.67).b*.2; }
float lot(float k) { return fract(sin(k*12.9898)*43758.5453); }
void section(inout vec3 col,inout float rough,inout vec3 n) {
  vec3 t=normalize(vec3(vWay.x,0.,vWay.y)),r=vec3(-t.z,0.,t.x),up=vec3(0.,1.,0.),N=vec3(dot(n,t),n.y,dot(n,r)),P=vLay.xyz;
  vec3 w=N*N*N*N; w/=w.x+w.y+w.z;
  vec3 q=P*uFace.y,gx=dFdx(q),gy=dFdy(q),tone=vec3(0.),bump=vec3(0.); vec2 body=vec2(0.);
  if (w.z>.02) { vec3 uv=vec3(q.xy,uFace.x); tone+=w.z*textureGrad(uSheetA,uv,gx.xy,gy.xy).rgb; vec4 b=textureGrad(uSheetB,uv,gx.xy,gy.xy); body+=w.z*b.zw; b=b*2.-1.; bump+=w.z*(t*b.x+up*b.y); }
  if (w.y>.02) { // a floor is seen along its whole length: the tile is laid with a new shift every few steps and blended in between (Quilez, texture repetition), so no row of it can be followed
    float k=marks(vec3(q.x*.9,4.,q.z*.9))*14.,i=floor(k),f=smoothstep(.25,.75,k-i); vec2 s0=fract(sin(vec2(3.1,7.7)*i)*43.7),s1=fract(sin(vec2(3.1,7.7)*(i+1.))*43.7);
    vec3 u=vec3(q.xz+s0,uFace.x),v=vec3(q.xz+s1,uFace.x);
    tone+=w.y*mix(textureGrad(uSheetA,u,gx.xz,gy.xz).rgb,textureGrad(uSheetA,v,gx.xz,gy.xz).rgb,f);
    vec4 b=mix(textureGrad(uSheetB,u,gx.xz,gy.xz),textureGrad(uSheetB,v,gx.xz,gy.xz),f); body+=w.y*b.zw; b=b*2.-1.; bump+=w.y*(t*b.x+r*b.y); }
  if (w.x>.02) { vec3 uv=vec3(q.zy+.71,uFace.x); tone+=w.x*textureGrad(uSheetA,uv,gx.zy,gy.zy).rgb; vec4 b=textureGrad(uSheetB,uv,gx.zy,gy.zy); body+=w.x*b.zw; b=b*2.-1.; bump+=w.x*(r*b.x+up*b.y); }
  col*=mix(vec3(1.),tone/.2159,uFace.w)*mix(1.,body.y,.6*uFace.w);
  rough=clamp(rough*mix(.7,1.2,body.x),.05,1.);
  // the large marks: clouds a few metres wide, then what belongs to the wall and what belongs to the floor
  float cloud=marks(vec3(P.x*.35,P.y*.6,P.z*.6)),wall=1.-smoothstep(.35,.8,N.y),ground=1.-wall;
  col*=.72+.56*cloud;
  if (wall>.01) {
    float low=smoothstep(2.6,.6,P.y+2.4*(cloud-.5));
    col*=mix(vec3(1.),vec3(.50,.51,.48),uSoil.x*low*wall);
    if (uSoil.y>0.) {
      float k=P.x/${no.toFixed(1)},id=floor(k+.5),far=abs(k-id)*${no.toFixed(1)},side=sign(P.z),px=fwidth(P.x);
      float wander=marks(vec3(id*7.,P.y*1.3,side*9.)),wide=.10+.5*wander*wander+px,wet=lot(id+side*3.7);
      float run=marks(vec3(P.x*2.6,P.y*.16,side*17.)),streak=smoothstep(.50,.74,run)*smoothstep(.40,.62,marks(vec3(P.x*.21,P.y*.12,side*5.)))*smoothstep(.75,.3,abs(N.y)); // on the crown water drips, it does not run
      col*=1.+.16*(lot(floor(k)+.5)-.5); // every pour has its own tone
      col*=1.-uSoil.y*wall*min(1.,.45*streak+(.12+.5*wet)*exp(-far/wide)*.10/wide*2.);
      col=mix(col,vec3(.36,.35,.32),uSoil.y*wall*step(.72,wet)*.45*exp(-far/(wide*.6))*smoothstep(.42,.6,wander)); // lime where a seam has wept
    }
  }
  if (ground>.01) { // what a slab carries: soot drawn out along the line by the trains, a joint at every pour, now and then the edge of dried water
    float drawn=marks(vec3(P.x*.045,11.,P.z*1.9)),fine=marks(vec3(P.x*.16,23.,P.z*7.5)),k=P.x/${no.toFixed(1)},far=abs(k-floor(k+.5))*${no.toFixed(1)},px=fwidth(P.x);
    float pool=marks(vec3(P.x*.42,31.,P.z*.8)),edge=smoothstep(.035,.0,abs(pool-.62))*.16+smoothstep(.60,.66,pool)*.13;
    col*=mix(1.,(.30+1.0*drawn+.40*fine)*(1.+.10*(lot(floor(k))-.5))*(1.-edge)*(1.-.42*min(1.,.012/(.012+px))*smoothstep(.012+px,.004,far)),ground);
    rough=clamp(rough*mix(1.,1.12-.3*edge,ground),.05,1.);
  }
  if (uSoil.z>0.) {
    float d=abs(abs(P.z)-vLay.w),on=exp(-d*d/2.)*smoothstep(1.1,.2,P.y)*smoothstep(-.3,.5,N.y);
    col=mix(col,vec3(.145,.110,.078)*(.55+.9*cloud)*mix(vec3(1.),tone/.2159,.7),uSoil.z*on);
  }
  n=normalize(n+bump*uFace.z);
}
`;var io=8,Oi=.18,qi=4,Ir=1,Nr=.2;var ea=12,_i=({hole:e,foot:t,through:o=.8})=>{if(e.length!==4)throw Error(`a way down has a hole of four corners, not of ${e.length}`);let a=[0,1,2].map(f=>e.reduce((m,d)=>m+d[f],0)/4),n=(f,m)=>[(e[m][0]-e[f][0])/2,(e[m][2]-e[f][2])/2],s=[a[0]-t[0],a[2]-t[1]],[r,l]=[n(0,1),n(1,2)].sort((f,m)=>Math.abs(m[0]*s[0]+m[1]*s[1])/Math.hypot(...m)-Math.abs(f[0]*s[0]+f[1]*s[1])/Math.hypot(...f));r[0]*s[0]+r[1]*s[1]<0&&(r=r.map(f=>-f));let i=Math.hypot(...r),c=Math.hypot(...l),u=r.map(f=>f/i);return[...a,o,...u,i,c,-(s[0]*u[0]+s[1]*u[1]),0,0,0]};function Ur(e){if(e.length>io)throw Error(`${e.length} ways down, and a field knows ${io}`);let t=new Float32Array(ea*io);return e.forEach((o,a)=>t.set(_i(o),ea*a)),{list:t,n:e.length}}var Gr=`
uniform vec4 uWell[${ea/4*io}]; uniform int uWells;
vec3 wellEdge(vec3 a,vec3 b) { float x=dot(a,b),y=abs(x),v=(.8543985+(.4965155+.0145206*y)*y)/(3.4175940+(4.1616724+y)*y); return cross(b,a)*(x>0.?v:.5*inversesqrt(max(1.-x*x,1e-7))-v); } // as three.js: the angle over its sine, over two pi
// of the hole with the corners P what lies before a surface that faces n
float wellBefore(vec3 P[4],vec3 n) {
  vec3 gone=vec3(0.),back=vec3(0.); float f=0.;
  for (int i=0;i<4;i++) {
    vec3 a=P[i],b=P[(i+1)&3]; float x=dot(a,n),y=dot(b,n); if (x<=0.&&y<=0.) continue;
    if (x<0.||y<0.) { vec3 q=normalize(x>y?x*b-y*a:y*a-x*b); if (x<0.) a=back=q; else b=gone=q; }
    f+=dot(wellEdge(a,b),n);
  }
  return max(0.,dot(gone,gone)*dot(back,back)>0.?f+dot(wellEdge(gone,back),n):f);
}
void wellLight(vec3 p,vec3 n,vec3 r,float a,inout float white,inout float shine) {
  for (int i=0;i<uWells;i++) {
    vec4 c=uWell[3*i],s=uWell[3*i+1]; float foot=uWell[3*i+2].x; vec2 d=p.xz-c.xz,q=vec2(dot(d,s.xy),d.y*s.x-d.x*s.y);
    if (q.x<=foot||q.x>s.z+${Ir.toFixed(1)}||abs(q.y)>s.w+${Ir.toFixed(1)}) continue;
    float h=max(c.y-p.y,${Nr}),k=c.w*smoothstep(foot,foot+${qi.toFixed(1)},q.x); if (c.y-p.y<${Nr}) q=clamp(q,-.9*s.zw,.9*s.zw);
    vec2 l=-s.zw-q,g=s.zw-q; vec3 P[4]=vec3[4](normalize(vec3(l.x,h,l.y)),normalize(vec3(g.x,h,l.y)),normalize(vec3(g.x,h,g.y)),normalize(vec3(l.x,h,g.y))),E=wellEdge(P[0],P[1])+wellEdge(P[1],P[2])+wellEdge(P[2],P[3])+wellEdge(P[3],P[0]);
    vec3 m=vec3(dot(n.xz,s.xy),n.y,n.z*s.x-n.x*s.y); float e=length(E),f=wellBefore(P,m); white+=k*(f+${Oi}*e*(1.-f));
    if (a>0.&&r.y>.01) { float t=h/r.y; vec2 at=abs(q+t*vec2(dot(r.xz,s.xy),r.z*s.x-r.x*s.y)),w=vec2(.1+(a+.1)*t),in_=1.-smoothstep(s.zw-w,s.zw+w,at); shine+=k*(1.-a)*in_.x*in_.y*mix(.35,1.,smoothstep(0.,.7,r.y)); } // low over the pavement stand walls and houses, the sky lies over them
  }
}
`;var $i=e=>[1,3,5].reduce((t,o)=>{let a=parseInt(e.slice(o,o+2),16)/255;return t*256+Math.round(255*Math.sqrt(a<=.04045?a/12.92:((a+.055)/1.055)**2.4))},0),Bi=({up:e=!1,at:t,every:o=20,gap:a=0,w:n=.017,color:s})=>{if(o>20||n>=1)throw Error("rules: every up to 20 m, w under 1 m");return[t,e?-o:o,Math.round(a*1e3)+n,$i(s)]},Wr=({w:e,h:t=1e4,gap:o=.003,bond:a=0,tone:n=.05,joint:s=.55,at:r=[0,t===1e4?-5e3:0],turned:l=!1,round:i=!1,rules:c=[]})=>{if(c.length>2)throw Error("a finish has two rules at most");return[[e,t,o,a+l+2*i+4*c.length],[n,s,...l?[r[1],r[0]]:r],...c.map(Bi)]},ta={declare:`attribute vec4 lay; attribute vec2 way; varying vec3 vLay; varying vec2 vWay;
`,place:`
 vLay=lay.xyz; vWay=(mat3(modelMatrix)*vec3(way.x,0.,way.y)).xz;`},Vr=`
varying vec3 vLay; varying vec2 vWay;
${Zt}
float apart(float n) { return smoothstep(1.,2.,n); } // shown() of light.js, which comes later in the program: n pixels to half a period
float lotOf(vec2 id) { vec3 q=fract(id.xyx*.1031); q+=dot(q,q.yzx+33.33); return fract((q.x+q.y)*q.z); }
// the tone of the tile at x of a row, a pixel across its edge takes its share of the next
float toneAt(float x,float row,float wide) { float i=floor(x),f=x-i; return mix(lotOf(vec2(i,row)),lotOf(vec2(i+(f<.5?-1.:1.),row)),clamp(.5-min(f,1.-f)/wide,0.,.5)); }
void ruled(inout vec3 col,inout float rough,vec2 p,vec2 f,vec4 R) {
  float every=abs(R.y),gap=floor(R.z)*.001/every,w=fract(R.z)/every,x=((R.y<0.?p.y:p.x)-R.x)/every,wide=(R.y<0.?f.y:f.x)/every,c=rowOf(x-.5*gap,w,wide);
  if (gap>0.) c=min(1.,c+rowOf(x+.5*gap,w,wide));
  vec3 k=vec3(floor(R.w/65536.),floor(mod(R.w/256.,256.)),mod(R.w,256.))/255.; col=mix(col,k*k,c); rough=mix(rough,max(rough,.5),c);
}
void tiled(inout vec3 col,inout float rough,vec3 n,vec4 A,vec4 B,vec3 wide) {
  float kind=floor(A.w); A.w-=kind;
  vec3 at=vLay; vec2 q,f; if (mod(kind,4.)>1.5 && at.z<0.) at.xz=-at.xz;
  if (abs(n.y)>.5) { q=at.xz; f=wide.xz; if (mod(kind,2.)>.5) { q=q.yx; f=f.yx; } } else if (abs(dot(n.xz,vWay))>.7) { q=at.zy; f=wide.zy; } else { q=at.xy; f=wide.xy; }
  vec2 p=q,pixel=f; q=(q-B.zw)/A.xy; f=max(f/A.xy,1e-5); vec2 d=A.z/A.xy;
  float row=floor(q.y),y=q.y-row,x=q.x+A.w*mod(row,2.),up=rowOf(x,d.x,f.x);
  if (A.w>0.) up=mix(.5*(rowOf(q.x,d.x,f.x)+rowOf(q.x+A.w,d.x,f.x)),up,apart(.5/f.y)); // a pixel that sees several rows sees the joints of both kinds
  float joint=1.-(1.-up)*(1.-rowOf(q.y,d.y,f.y)),clear=apart(.5/max(f.x,f.y));
  if (clear>0.) { // tiles under two pixels are their mean tone
    float next=row+(y<.5?-1.:1.),over=clamp(.5-min(y,1.-y)/f.y,0.,.5),t=toneAt(x,row,f.x);
    if (over>0.) t=mix(t,toneAt(q.x+A.w*mod(next,2.),next,f.x),over);
    col*=1.+B.x*(2.*t-1.)*clear;
  }
  col*=mix(1.,B.y,joint); rough=mix(rough,max(rough,.8),joint);
  if (kind>3.5) { ruled(col,rough,p,pixel,ruleOf(0)); if (kind>7.5) ruled(col,rough,p,pixel,ruleOf(1)); }
}
`;var Ii=4,jr=1024;var oa=[6,8];var bc=Ur([]);var gt=`
// a lamp too bright for the picture keeps its colour instead of turning white in every channel (the picture holds nothing above 1)
vec3 heldGlow(vec3 e) { return e*min(1.,1.5/max(max(e.r,max(e.g,e.b)),1e-4)); }
uniform highp sampler2D uLampCells,uLampList; uniform vec4 uLampGrid; uniform vec3 uLampTint; uniform float uExposure,uUsed;
uniform vec4 uHeadAt,uHeadTo,uTailAt,uComing,uComingTo,uParted; uniform vec3 uTailTo; uniform vec4 uDay[2];
#define FIELD_SKY
${Ar}
${Gr}
${Mr}
${Or}
// highlight of a tube on a smooth surface: the point of the tube nearest to the mirrored ray, widened by the tube's length (Karis 2013)
// what it depends on besides the smoothness: x: how near the half angle is to the normal, squared (<0: not seen), y: the tube's length over its distance, z: the light
vec3 tubeSeen(vec4 P,vec4 A,vec3 p,vec3 n,vec3 r,float own,out vec3 L) {
  vec3 L0=P.xyz-A.xyz*A.w-p,D=A.xyz*2.*A.w; float rd=dot(r,D),dd=dot(D,D);
  float t=clamp((dot(r,L0)*rd-dot(L0,D))/max(dd-rd*rd,1e-4),0.,1.); L=L0+D*t; float d=length(L); L/=d;
  float nl=dot(n,L); if (nl<=0.||d>TUBE_REACH) return vec3(-1.,0.,0.);
  float nh=max(dot(n,normalize(L-reflect(r,n))),0.);
  return vec3(nh*nh,2.*own/(3.*d),P.w*2.*own/(d*d+.01)*nl*.25/3.14159*smoothstep(TUBE_REACH,TUBE_REACH*.75,d));
}
float tubeGloss(vec3 S,float a) { float a2=a*a,q=S.x*(a2-1.)+1.; return a2/(q*q)*(a/min(1.,a+S.y)); }
vec4 lampTexel(int k) { return texelFetch(uLampList,ivec2(k%${jr},k/${jr}),0); }
// the lamps alone
void fieldLamps(vec3 p,vec3 n,vec3 r,float a,float ac,out vec3 white,out vec3 shine,out vec3 coat) {
  vec2 lux=vec2(0.),s=vec2(0.),c=vec2(0.); ivec2 cell=ivec2(floor((p.xz-uLampGrid.xy)/${Ii.toFixed(1)}));
  if (all(greaterThanEqual(cell,ivec2(0)))&&all(lessThan(cell,ivec2(uLampGrid.zw)))) {
    vec4 list=texelFetch(uLampCells,cell,0); int from=int(list.x),told=int(list.y),rows=told&255,sum=rows+(told>>8&255),count=a>0.||ac>0.?sum+(told>>16):sum,hall=int(list.w)&255,kept=rows+(int(list.w)>>8); float held=0.;
    if (hall>0) { int g=3*(hall-1); vec3 all=bakedLight(lampTexel(g),lampTexel(g+1),lampTexel(g+2),p,n); lux+=all.x*vec2(all.y,1.-all.y); held=all.z; }
    // first the tubes of rows that are near, none of them where the point lies lower than that; then the single lamps, those first (up to kept) whose light the hall holds; then the rows as they are mirrored
    for (int i=p.y<list.z?rows:0;i<count;i++) {
      vec4 P=lampTexel(from+3*i),A=lampTexel(from+3*i+1);
      int k=A.w<0.?1:0; A.w=abs(A.w); // neutral white is marked by a minus
      // of a row's tubes most are only near the cell, not near the point: they are left before anything is worked out
      vec3 L=P.xyz-p; float t=dot(L,A.xyz),near=length(L-A.xyz*(i<sum?clamp(t,-A.w,A.w):t)),beside;
      if (i<rows?near>${eo[1].toFixed(1)}:i>=sum&&near>${oa[1].toFixed(1)}) continue;
      vec4 F=lampTexel(from+3*i+2);
      if (i<sum) {
        float e=0.; tubeLight(P,A,vec4(F.xyz,max(F.w,0.)),p,n,e);
        beside=i<rows?1.-smoothstep(${eo[0].toFixed(1)},${eo[1].toFixed(1)},near):i>=kept?1.:1.-held*smoothstep(${Zo[0].toFixed(1)},${Zo[1].toFixed(1)},near); lux[k]+=e*beside;
        if (i<rows) continue; // a single lamp is mirrored as far as it is summed: the hall's things do not mirror the tunnel's
      } else beside=1.-smoothstep(${oa[0].toFixed(1)},${oa[1].toFixed(1)},near);
      if (a<=0.&&ac<=0.) continue;
      vec3 to,S=tubeSeen(P,A,p,n,r,F.w<0.?-F.w:A.w,to); // of a row, the length of one of its tubes
      if (S.x<0.) continue;
      float ax=dot(to,A.xyz); beside*=S.z*(.25+.75*max(0.,-dot(to,F.xyz)))*(${.1.toFixed(4)}+${vt.toFixed(4)}*sqrt(max(0.,1.-ax*ax)));
      if (a>0.) s[k]+=beside*tubeGloss(S,a);
      if (ac>0.) c[k]+=beside*tubeGloss(S,ac);
    }
  }
  vec3 beam=p-uHeadAt.xyz; float far=length(beam); beam/=max(far,1e-3);
  float off=acos(clamp(dot(beam,uHeadTo.xyz),-1.,1.));
  white=(lux.x*uLampTint+lux.y+uHeadAt.w*(1.-smoothstep(0.,uHeadTo.w,off))*max(0.,-dot(n,beam))/max(far*far,.25)*vec3(.93,.95,1.))/3.14159;
  vec3 behind=p-uTailAt.xyz; float d2=max(dot(behind,behind),.05); behind*=inversesqrt(d2);
  white.r+=uTailAt.w*max(0.,dot(behind,uTailTo))*max(0.,-dot(n,behind))/(d2*3.14159);
  shine=s.x*uLampTint+s.y; coat=c.x*uLampTint+c.y;
  if (uComing.w>0.) { // what comes towards the eye lies in every smooth thing between: the heads of the rails above all
    vec3 L=uComing.xyz-p; float d=max(length(L),.5); L/=d; float along=dot(-L,uComingTo.xyz),nl=dot(n,L);
    if (nl>0.&&along>0.) {
      vec4 g=smoothstep(uParted-6.,uParted,vec4(d*along)); float open=(1.-g.x*(1.-g.y))*(1.-g.z*(1.-g.w));
      float c2=max(along*along,1e-6),fall=1.+(1.-c2)/(c2*uComingTo.w*uComingTo.w); vec3 e=uComing.w/(fall*fall)*open*nl/(d*d)*vec3(1.,.95,.86); white+=e/3.14159;
      float nh=max(dot(n,normalize(L-reflect(r,n))),0.); nh*=nh;
      if (a>0.) { float a2=a*a,q=nh*(a2-1.)+1.; shine+=e*.25/3.14159*a2/(q*q); }
      if (ac>0.) { float a2=ac*ac,q=nh*(a2-1.)+1.; coat+=e*.25/3.14159*a2/(q*q); }
    }
  }
  white*=uUsed; shine*=uUsed; coat*=uUsed;
}
// the lamps and the day. The light of the open is that of the scene already: what the callers multiply by is taken out of it, and the eye in the open does not see it darker
void fieldLight(vec3 p,vec3 n,vec3 r,float a,float ac,out vec3 white,out vec3 shine,out vec3 coat) {
  fieldLamps(p,n,r,a,ac,white,shine,coat);
  vec3 day,bright; fieldSky(p,n,r,max(a,ac),day,bright); if (uWells>0) { float w=0.,s=0.; wellLight(p,n,r,max(a,ac),w,s); day+=w*uOpenSky; bright+=s*uOpenSky; } white+=day/uExposure; bright/=uExposure; if (a>0.) shine+=bright; if (ac>0.) coat+=bright;
}
// what a surface mirrors, f0 straight on: the tubes, and its surroundings, a third as bright as a white surface there (추정)
vec3 fieldMirror(vec3 white,vec3 shine,vec3 f0,float a,float facing) {
  return (f0+(max(vec3(1.-sqrt(a)),f0)-f0)*pow(1.-facing,5.))*(white*.33+shine);
}
`,Ni=`
varying float vSide; uniform vec3 uHall,uHallTones;
vec3 paneMirror(vec3 p,vec3 n,vec3 eye,vec3 white,vec3 shine) {
  vec3 r=reflect(eye,n),room=white*.06;
  if (vSide>0.) {
    float up=((r.y<0.?uHall.x:uHall.y)-p.y)/(abs(r.y)<1e-4?(r.y<0.?-1e-4:1e-4):r.y),out_=uHall.z/max(dot(r,n),1e-3),t=min(max(min(up,out_),0.),80.);
    vec3 at=p+r*t,face=up<out_?vec3(0.,r.y<0.?1.:-1.,0.):-n,w,s,c;
    fieldLight(at,face,face,0.,0.,w,s,c);
    room=w*(up<out_?(r.y<0.?uHallTones.x:uHallTones.y):uHallTones.z);
  }
  return (.08+.92*pow(1.-abs(dot(n,eye)),5.))*(room+shine);
}
`,lo=[.62,.3],Ui=(e,t)=>t<lo[0]||e>lo[1],Kr=({opacity:e=1})=>e<1;var aa=8,Gi=e=>{if(e.some(o=>o.detail?.rib||Kr(o)!==Kr(e[0])))throw Error("A table holds either what one sees through or what one does not, and nothing with ribs");let t=new Float32Array(4*aa*e.length);return e.forEach(({color:o,opacity:a=1,metalness:n=0,roughness:s=.8,detail:r,glow:l,tile:i},c)=>[[o.r,o.g,o.b,a],[n,s],r?te(r).uWorn.value.toArray():[],l??[],...i?Wr(i):[]].forEach((u,f)=>t.set(u,4*(aa*c+f)))),Object.assign(new A(t,aa,e.length,P,B),{needsUpdate:!0})},so={vertex:`attribute float row; flat varying float vRow;
`,place:`
 vRow=row;`,fragment:`flat varying float vRow; uniform highp sampler2D uRows; vec4 vTone,vWorn,vTile,vTiled; vec2 vSurface; vec3 vGlow;
vec4 ofRow(int k) { return texelFetch(uRows,ivec2(k,int(vRow+.5)),0); }
`,take:"vTone=ofRow(0); vSurface=ofRow(1).xy; vWorn=ofRow(2); vGlow=ofRow(3).rgb; vTile=ofRow(4); vTiled=vTile.x>0. ? ofRow(5) : vec4(0.);"},Wi={fragment:`vec4 ruleOf(int k) { return ofRow(6+k); }
`+Vr};function Xr({values:e,field:t,metalness:o=0,roughness:a=.8,glow:n=null,detail:s,section:r,sheets:l,dots:i,pane:c,rows:u,words:f,on:m=!1,lit:d=!1}){if(f&&!u)throw Error("Words have their ink in a table (rows)");(r||c||u)&&(s=null);let h=new G({...e,fog:!1}),p=Ui(o,a),v=oo(s),y=u&&Gi(u);y&&h.addEventListener("dispose",()=>y.dispose());let E=!i&&(!!c||(u?u[0].opacity:h.opacity)<1),b=E||!!i;E&&he(h,{through:1-h.opacity,own:!0,on:m,behind:d?"behindPane":"0.",haze:"hazeOf(uSurface.y)",...u&&{clear:u.every(x=>(x.opacity??1)<=1-Xt[1])}}),i&&(Object.assign(h,{transparent:!0,depthWrite:!1,forceSinglePass:!0}).userData.layer=pt.onGlass),f&&(Object.assign(h,{transparent:!0,depthWrite:!1,forceSinglePass:!0,polygonOffset:!0,polygonOffsetFactor:-2,polygonOffsetUnits:-2}),m&&(h.userData.layer=pt.onGlass));let k=v||u&&!f;return h.customProgramCacheKey=()=>"lamp-field:"+(u?["rows",+E,+d,...f?["words"]:[]]:[+b,+!!n,+p,v,+!!r,+!!i,+!!c,+E,+d]).join("."),h.onBeforeCompile=x=>{Object.assign(x.uniforms,t.uniforms,{uSurface:{value:new O(o,a)}},k&&te(s??{}),r&&$r(r,l),i&&ao(i),c&&{uHall:{value:new R(c.floor,c.ceiling,c.deep)},uHallTones:{value:new R(...c.tones)}},n&&{uGlow:{value:new R(...n)}},u&&{uRows:{value:y}},f&&_r(f)),x.vertexShader=(u?so.vertex+(f?Qo:ta).declare:"")+(c?`attribute float side; varying float vSide;
`:"")+(r?Jo.declare:"")+(i?Ue.declare:"")+`varying vec3 vFieldAt,vFieldNormal;
`+x.vertexShader.replace("#include <begin_vertex>",`
      #include <begin_vertex>
      vec4 fieldAt=vec4(transformed,1.); vec3 fieldNormal=normal;
      #ifdef USE_SKINNING
        fieldAt=skinMatrix*fieldAt; fieldNormal=objectNormal; // parts that move as one mesh (a lift)
      #endif
      #ifdef USE_INSTANCING
        fieldAt=instanceMatrix*fieldAt; fieldNormal=mat3(instanceMatrix)*fieldNormal;
      #endif
      vFieldAt=(modelMatrix*fieldAt).xyz; vFieldNormal=mat3(modelMatrix)*fieldNormal;${r?Jo.place:""}${i?Ue.place:""}${c?`
 vSide=side;`:""}${u?so.place+(f?Qo:ta).place:""}`),x.fragmentShader="varying vec3 vFieldAt,vFieldNormal;"+(E?hr:"")+(d?`float behindPane=0.;
`:"")+gt+(u?so.fragment+`#define uSurface vSurface
#define uGlow vGlow
`:"uniform vec2 uSurface;"+(n?"uniform vec3 uGlow;":""))+(f?qr:u?xt().replace("uniform vec4 uWorn;",`
#define uWorn vWorn
`)+Wi.fragment:v?xt(v):"")+(r?Br:"")+(i?ro:"")+(c?Ni:"")+`
`+x.fragmentShader.replace("#include <color_fragment>",`
      #include <color_fragment>${f?`
      float ink=inked(); if (ink<.004) discard; diffuseColor.a*=ink;`:""}${u?`
      `+so.take+" diffuseColor*=vTone;":""}
      {
        vec3 n=normalize(vFieldNormal)${b?"":"*(gl_FrontFacing?1.:-1.)"},eye=normalize(vFieldAt-cameraPosition),white,shine,coat; float rough=uSurface.y;
        ${k?"worn(diffuseColor.rgb,rough,vFieldAt,n);":r?"section(diffuseColor.rgb,rough,n);":""}${u&&!f?" { vec3 wide=fwidth(vLay); if (vTile.x>0.) tiled(diffuseColor.rgb,rough,n,vTile,vTiled,wide); }":""}
        float a=${c?".02":"max(.04,rough*rough)"};
        fieldLight(vFieldAt,n,reflect(eye,n),${u?`uSurface.y<${lo[0]}||uSurface.x>${lo[1]}?a:0.`:p?"a":"0."},0.,white,shine,coat);
        ${c?`vec3 mirror=paneMirror(vFieldAt,n,eye,white,shine)*uExposure;
        diffuseColor.rgb=diffuseColor.rgb*white*uExposure*diffuseColor.a*GLASS_HAZE+mirror;`:`
        vec3 seen=diffuseColor.rgb*(1.-uSurface.x)*white${E?"*diffuseColor.a*GLASS_HAZE":""}
          +fieldMirror(white,shine,mix(vec3(.04),diffuseColor.rgb,uSurface.x),a,${b?"abs(dot(n,eye))":"max(0.,-dot(n,eye))"}); // a sheet seen from behind mirrors as from before, not in full
        ${n||u?"seen+=uGlow*uUsed; ownLight=uGlow*uUsed*uExposure;":""}${d?"behindPane=.18*white.g*uExposure;":""}
        diffuseColor.rgb=seen*uExposure;${i?" diffuseColor.a*=dotted();":""}`}
      }`)},h}var Ge={int:1,float:1,vec2:2,vec3:3,vec4:4},Vi="xyzw";function ji(e){let t=[],o=[];for(let[a,[n,,s,r]]of Object.entries(e).sort((l,i)=>Ge[i[1][0]]-Ge[l[1][0]])){let l=Ge[n];if(!l)throw Error(`${a}: a row holds ${Object.keys(Ge).join(", ")} and no ${n}`);let i=t.findIndex(c=>c>=l);i<0&&(i=t.push(4)-1),o.push({name:a,type:n,texel:i,from:4-t[i],when:s,times:r}),t[i]-=l}return{wide:t.length,places:o}}function Ki(e,{places:t,wide:o}){let a=new Map(t.map(c=>[c.name,c])),n=new Set,s=e.replace(/\buniform\s+((?:highp|mediump|lowp)\s+)?(\w+)\s+([^;]+);/g,(c,u="",f,m)=>{let d=m.split(",").map(v=>v.trim()),h=d.filter(v=>a.has(v)),p=d.filter(v=>!a.has(v));if(!h.length)return c;for(let v of h){if(a.get(v).type!==f)throw Error(`${v} is a ${f} in the program and a ${a.get(v).type} in the table`);n.add(v)}return`${p.length?`uniform ${u}${f} ${p.join(",")}; `:""}${f} ${h.join(",")};`}),r=t.filter(c=>!n.has(c.name)&&!c.when).map(c=>c.name);if(r.length)throw Error("The program has no uniform "+r.join(", "));let l=t.map(({name:c,texel:u,from:f,type:m,when:d,times:h})=>{let p=`row${u}.${Vi.slice(f,f+Ge[m])}${h?"*"+h:""}`,v=m==="int"?`${c}=int(floor(${p}+.5));`:`${c}=${p};`;return d?`
#ifdef ${d}
${v}
#endif
`:v}).join(" ");return"flat varying float vRow; uniform highp sampler2D uRows;"+[...new Set(t.flatMap(c=>c.times??[]))].map(c=>` uniform float ${c};`).join("")+`
`+s.replace(/void\s+main\s*\(\s*\)\s*\{/,`void readRow() { int k=int(vRow+.5); ${Array.from({length:o},(c,u)=>`vec4 row${u}=texelFetch(uRows,ivec2(${u},k),0);`).join(" ")} ${l} }
void main() { readRow();`)}function Xi(e,t){let o=ji(e),a=new Float32Array(4*o.wide*t.length);t.forEach((s,r)=>{for(let{name:l,texel:i,from:c,type:u}of o.places){let f=e[l][1](s),m=f==null?[]:typeof f=="number"?[f]:f.toArray?f.toArray():f;if(m.length>Ge[u]||m.some(d=>!Number.isFinite(d)))throw Error(`${l} of finish ${r}: ${m}`);a.set(m,4*(o.wide*r+i)+c)}});let n=Object.assign(new A(a,o.wide,t.length,P,B),{needsUpdate:!0});return{picture:n,into(s){s.uniforms.uRows={value:n},s.vertexShader=`attribute float row; flat varying float vRow;
`+s.vertexShader.replace(/void\s+main\s*\(\s*\)\s*\{/,"$& vRow=row;"),s.fragmentShader=Ki(s.fragmentShader,o)},dispose(){n.dispose()}}}var Yi=["side","transparent","depthWrite","depthTest","blending","blendSrc","blendDst","blendSrcAlpha","blendDstAlpha","polygonOffset","polygonOffsetFactor","polygonOffsetUnits","alphaTest","alphaToCoverage","flatShading","fog","map","alphaMap","emissiveMap","normalMap","roughnessMap","metalnessMap","envMapIntensity","ior","specularIntensity","vertexColors"];function co(e,t,o={}){let[a]=e,n=i=>JSON.stringify([i.customProgramCacheKey(),i.defines??null,i.clearcoat>0,i.sheen>0,i.userData.layer??null,i.userData.order??null]);e.forEach((i,c)=>{let u=n(i)!==n(a)?"program":Yi.find(f=>i[f]!==a[f]);if(u)throw Error(`Finish ${c} (${i.name||"without a name"}) cannot share a draw with the first: another ${u}`)});let s=Xi(t,e),r=a.onBeforeCompile,l=a.customProgramCacheKey();return a.onBeforeCompile=(i,c)=>{r.call(a,i,c),s.into(i);for(let[u,f]of Object.entries(o))i.uniforms[u]={get value(){return f(a)}}},a.customProgramCacheKey=()=>l+":rows",a.addEventListener("dispose",()=>s.dispose()),a}var Zi=`varying vec3 vW; varying vec3 vL; varying vec3 vO;
uniform vec4 uStrip;
uniform vec4 uAged; /* wave, dust, grime, metres between ribs: 0 where there is none */
uniform vec4 uMore; /* sheet, stain, share of the light outside, 1: the corners say what is hidden */
float h3(vec3 p){ p=fract(p*vec3(.1031,.1030,.0973)); p+=dot(p,p.yxz+33.33); return fract((p.x+p.y)*p.z); }
float n3(vec3 p){ vec3 i=floor(p),f=fract(p); f=f*f*(3.-2.*f); return mix(mix(mix(h3(i),h3(i+vec3(1,0,0)),f.x),mix(h3(i+vec3(0,1,0)),h3(i+vec3(1,1,0)),f.x),f.y),mix(mix(h3(i+vec3(0,0,1)),h3(i+vec3(1,0,1)),f.x),mix(h3(i+vec3(0,1,1)),h3(i+vec3(1,1,1)),f.x),f.y),f.z); }
float h2(vec2 p){ vec3 q=fract(p.xyx*.1031); q+=dot(q,q.yzx+33.33); return fract((q.x+q.y)*q.z); }
float n2(vec2 p){ vec2 i=floor(p),f=fract(p); f=f*f*(3.-2.*f); return mix(mix(h2(i),h2(i+vec2(1,0)),f.x),mix(h2(i+vec2(0,1)),h2(i+vec2(1,1)),f.x),f.y); }
float roomLight(vec3 p,vec3 n){ float e=0.; for(int s=-1;s<=1;s+=2){ vec3 L=vec3(0.,max(uStrip.x-p.y,.03),float(s)*uStrip.y-p.z); float r=length(L); e+=(max(dot(n,L)/r,0.)+.5*abs(n.x))*(L.y/r)/max(r,.25); } return .34+.62*e; }
`,Qi=`{ vec3 n=inverseTransformDirection(normal,viewMatrix),eye=normalize(vW-cameraPosition),white,shine,coat; float a=max(.04,roughnessFactor*roughnessFactor),ac=0.;
      #ifdef USE_CLEARCOAT
      if (material.clearcoat>.01) ac=max(.02,material.clearcoatRoughness*material.clearcoatRoughness);
      #endif
      fieldLight(vW,n,reflect(eye,n),roughnessFactor<.62||metalnessFactor>.3?a:0.,ac,white,shine,coat);
      float facing=max(0.,-dot(n,eye)); INSIDE
      reflectedLight.directDiffuse=reflectedLight.directSpecular=vec3(0.);
      reflectedLight.indirectDiffuse=diffuseColor.rgb*(1.-metalnessFactor)*white*uExposure;
      reflectedLight.indirectSpecular=fieldMirror(white,shine,mix(vec3(.04),diffuseColor.rgb,metalnessFactor),a,facing)*uExposure;
      #ifdef USE_CLEARCOAT
      clearcoatSpecularDirect=vec3(0.); clearcoatSpecularIndirect=(.04+.96*pow(1.-facing,5.))*(white*.33+coat)*uExposure;
      #endif
      }`,Qr=`vec3 geometryPosition=-vViewPosition,geometryNormal=normal,geometryViewDir=normalize(vViewPosition),geometryClearcoatNormal=vec3(0.);
      #ifdef USE_CLEARCOAT
      geometryClearcoatNormal=clearcoatNormal;
      #endif`,Ji=Qr+`
      material.dfg=texture2D(dfgLUT,vec2(material.roughness,saturate(dot(geometryNormal,geometryViewDir)))).rg;
      vec3 irradiance=vec3(0.),iblIrradiance=vec3(0.),radiance=vec3(0.),clearcoatRadiance=vec3(0.);`,Jr=e=>`{ float in_=${e?"uStrip.w":"uMore.z"}; ${e?"reflectedLight.directDiffuse*=in_; reflectedLight.indirectDiffuse*=in_;":""} reflectedLight.directSpecular*=in_; reflectedLight.indirectSpecular*=in_;
      #ifdef USE_CLEARCOAT
      clearcoatSpecularDirect*=in_; clearcoatSpecularIndirect*=in_;
      #endif
      }`,es=e=>mt.lights_fragment_end+` /* written out: inlay.js puts the mirror of a room before the #include */
      ${Jr(e)}
      ${e?"reflectedLight.indirectDiffuse+=diffuseColor.rgb*(1.-metalnessFactor)*roomLight(vL,normalize(vO)*faceDirection)*uStrip.z*uExposure*vec3(1.,.98,.93);":""}
      }
      if (day<1.) { ReflectedLight sunlit=reflectedLight;
      #ifdef USE_CLEARCOAT
      vec3 coatDirect=clearcoatSpecularDirect,coatIndirect=clearcoatSpecularIndirect;
      #endif
      ${Qi.replace("INSIDE",e?ts:"")}
      ${e?"":`reflectedLight.indirectSpecular*=uMore.z; /* what a cab mirrors of the lamps in the tunnel: the same share as of the day, or it jumps at the mouth */
      #ifdef USE_CLEARCOAT
      clearcoatSpecularIndirect*=uMore.z;
      #endif`}
      if (day>0.) {
      reflectedLight.directDiffuse=sunlit.directDiffuse*day; reflectedLight.directSpecular=sunlit.directSpecular*day;
      reflectedLight.indirectDiffuse=mix(reflectedLight.indirectDiffuse,sunlit.indirectDiffuse,day); reflectedLight.indirectSpecular=mix(reflectedLight.indirectSpecular,sunlit.indirectSpecular,day);
      #ifdef USE_CLEARCOAT
      clearcoatSpecularDirect=coatDirect*day; clearcoatSpecularIndirect=mix(clearcoatSpecularIndirect,coatIndirect,day);
      #endif
      } }
      totalEmissiveRadiance=heldGlow(totalEmissiveRadiance*uExposure);`,ts="white*=uStrip.w; shine*=uStrip.w; coat*=uStrip.w; white+=roomLight(vL,normalize(vO)*faceDirection)*uStrip.z*vec3(1.,.98,.93);",os=`if (uMore.w>0.) { float open=1.-vHidden,nv=saturate(dot(geometryNormal,geometryViewDir)),sun=min(1.,open*1.6);
    reflectedLight.indirectDiffuse*=openDiffuse(open,material.diffuseColor); reflectedLight.indirectSpecular*=openMirror(open,nv,material.roughness); reflectedLight.directDiffuse*=sun; reflectedLight.directSpecular*=sun;
  #ifdef USE_CLEARCOAT
    clearcoatSpecularIndirect*=openMirror(open,saturate(dot(geometryClearcoatNormal,geometryViewDir)),material.clearcoatRoughness); clearcoatSpecularDirect*=sun;
  #endif
  }`,Yr=new Map,as=e=>({diffuse:["vec3",t=>t.color],opacity:["float",t=>t.opacity],emissive:["vec3",t=>t.emissive,void 0,"uShine"],roughness:["float",t=>t.roughness],metalness:["float",t=>t.metalness],...e.clearcoat>0&&{clearcoat:["float",t=>t.clearcoat],clearcoatRoughness:["float",t=>t.clearcoatRoughness]},...e.sheen>0&&{sheenColor:["vec3",t=>t.sheenColor.clone().multiplyScalar(t.sheen)],sheenRoughness:["float",t=>t.sheenRoughness]},uAged:["vec4",t=>t.userData.own.aged.value],uMore:["vec4",t=>t.userData.own.more.value],...e.defines?.GLASS&&{uHaze:["float",t=>Uo(t.roughness)]},...e.defines?.FALLEN==="uFallen"&&{uFallen:["float",t=>t.userData.own.fallen]},...e.userData.fin&&Object.fromEntries(["uFA","uFB","uCell","uFW","uFC","uFD","uSheen","uKind"].map(t=>[t,[t==="uKind"?"int":/^u(FC|FD|Sheen)$/.test(t)?"vec3":"vec4",o=>o.userData.fin[t].value]]))});function en({rows:e,...t}){if(!e)return Zr(t);let o={resources:Wo(),...t},a=e.map(c=>c.detail??o.detail),n=e.map(c=>Zr({...o,...c,among:a,values:{...o.values,...c.values}})),s=n.filter(c=>c.emissive.getHex()),r=s[0]?.emissiveIntensity??1,l=s.find(c=>c.emissiveIntensity!==r);if(l)throw Error(`What shines in one draw shines alike: ${r} and ${l.emissiveIntensity} (${l.name||"without a name"})`);let i=co(n,as(n[0]),{uShine:c=>c.emissiveIntensity});return i.emissiveIntensity=r,i}function Zr({values:{through:e,...t},detail:o={},resources:a=Wo(),strip:n,finish:s,field:r,volume:l=!1,share:i=1,before:c,fallen:u=!1,hidden:f=!1,among:m=[o]}){l&&(r||(n=null),s??={k:"paint"});let d=!n&&!l,h=!!c||d&&e!==void 0,p=new jt(t),v=s?.k==="pane";(e!==void 0||v)&&he(p,{through:e??1,own:v||s?.k==="glass",on:v,...s?.lines&&{clear:!1},...v?{behind:"0."}:r&&{behind:"OUTDOORS*fieldDay(vW)"},...h&&{room:`vO.z*vL.z>0.?uBehind${r?"*uExposure":""}:0.`,...!c&&!s?.lines&&{clear:e>=Xt[1]}},haze:"uHaze"});let{wave:y=0,sheet:E=0,dust:b=0,grime:k=0,stain:x=0,rib:Q=0}=o,ce={value:new g(y,b,k,Q)},ye={value:new g(E,x,i,f?1:0)},De=e!==void 0||v,Po=t.clearcoat>0,ue=w=>m.some(fe=>fe?.[w]>0),H={outside:d,wave:d||ue("wave"),dust:d&&!De&&!Po||ue("dust"),grime:d&&!De||ue("grime"),rib:ue("rib"),sheet:ue("sheet"),stain:ue("stain"),fin:s&&Rr(s.k),room:!!n,under:!!r,volume:l,two:l&&!!a.uRoomBright,behind:h};if(f&&(n||l||i<1))throw Error("A surface with a light of its own is not dimmed by what stands round it");p.userData.own={aged:ce,more:ye,fallen:u?1:0},s&&Sr(p,{fin:s}),l&&(p.sheen=0),p.onBeforeCompile=w=>{w.uniforms.uAged=ce,w.uniforms.uMore=ye,p.defines?.GLASS&&(w.uniforms.uHaze={value:Uo(p.roughness)}),d&&(w.uniforms.uFallen={value:u?1:0}),n&&(w.uniforms.uStrip=n),r&&Object.assign(w.uniforms,r.uniforms),h&&(w.uniforms.uBehind=c??{value:0}),s&&Object.assign(w.uniforms,a,p.userData.fin);let fe=[w.vertexShader,w.fragmentShader],ct=Yr.get(Pe)??Yr.set(Pe,[]).get(Pe),$t=ct.find(Ga=>Ga[0]===fe[0]&&Ga[1]===fe[1]);if($t){[,,w.vertexShader,w.fragmentShader]=$t;return}w.vertexShader=w.vertexShader.replace("#include <common>",`#include <common>
varying vec3 vW; varying vec3 vL; varying vec3 vO;`).replace("#include <fog_vertex>",`#include <fog_vertex>
      vec4 wq=vec4(transformed,1.);
      #ifdef USE_INSTANCING
      wq=instanceMatrix*wq;
      #endif
      vL=wq.xyz; vO=normal;
      #ifdef USE_BATCHING
      wq=batchingMatrix*wq;
      #endif
      vW=(modelMatrix*wq).xyz;`),d&&(w.vertexShader=w.vertexShader.replace("varying vec3 vW;","attribute vec4 hidden; varying float vHidden; varying vec3 vW;").replace("vL=wq.xyz;","vHidden=hidden.w; vL=wq.xyz;"));let S=w.fragmentShader.replace("#include <common>",`#include <common>
`+(p.defines?.GLASS?`uniform float uHaze;
`:"")+(h?`uniform float uBehind;
`:"")+(d?`uniform float uFallen;
varying float vHidden;
`+pr:"")+Zi+(r?gt:"")+(l?(H.two?`
#define ROOM_TWO
`:"")+Fr+`
#define ROOM_LEVEL `+(r?"(uRoomLevel*uExposure)":"uRoomLevel"):"")+`
//finish
`);H.wave&&(S=S.replace("#include <normal_fragment_maps>",`#include <normal_fragment_maps>
      if (uAged.x>0.) { float far=1./(1.+wide.x*30.); vec3 q=vec3(vL.x*.85,vL.y*1.9,sign(vL.z)*7.); float e=.06; vec2 g=vec2(n3(q+vec3(e,0,0))-n3(q-vec3(e,0,0)),n3(q+vec3(0,e,0))-n3(q-vec3(0,e,0)))/(2.*e); vec3 d=(viewMatrix*vec4(g.x,g.y,0.,0.)).xyz*uAged.x*far; normal=normalize(normal+d*smoothstep(.75,.95,abs(inverseTransformDirection(normal,viewMatrix).z))); }`).replace("#include <clearcoat_normal_fragment_maps>",`#include <clearcoat_normal_fragment_maps>
#ifdef USE_CLEARCOAT
 if (uAged.x>0.) clearcoatNormal=normal;
#endif`)),H.sheet&&(S=S.replace("#include <normal_fragment_maps>",`#include <normal_fragment_maps>
      { float far=1./(1.+pow(wide.x*14.,2.)),side=smoothstep(.75,.95,abs(inverseTransformDirection(normal,viewMatrix).z)),e=.1; vec2 q=vec2(vL.x*1.7+sign(vL.z)*31.,vL.y*2.3); q.x+=.5*n2(q*1.9+7.); vec2 r=q*vec2(4.1,2.6)+19.; float a=n2(q),b=n2(r);
        vec2 g=(vec2(n2(q+vec2(e,0.)),n2(q+vec2(0.,e)))-a)/e*vec2(.055,.085)+(vec2(n2(r+vec2(e,0.)),n2(r+vec2(0.,e)))-b)/e*vec2(.030,.022)*far; normal=normalize(normal+(viewMatrix*vec4(g,0.,0.)).xyz*side*mix(.35,1.,far)*uMore.x); }`).replace("#include <roughnessmap_fragment>",`#include <roughnessmap_fragment>
      roughnessFactor*=mix(1.,mix(.28,.80,uneven),min(1.,uMore.x));`).replace("#include <color_fragment>",`#include <color_fragment>
      float uneven=n2(vec2(vL.x*1.5,vL.y*.8+5.))*.45+n2(vec2(vL.x*8.,vL.y*.8+40.))*.55; if (uMore.x>0.) diffuseColor.rgb*=.86+.24*uneven;`)),H.rib&&(S=S.replace("#include <color_fragment>",`#include <color_fragment>
      vec2 slope=vec2(0.,1.); if (uAged.w>0.) { float u=vL.x/uAged.w,f=wide.x/uAged.w,w=max(f,1e-4)*1.25,a=u-.5*w,b=u+.5*w; vec4 lo=vec4(0.,.62,.74,0.),hi=vec4(.12,.74,1.,0.);
        vec4 cover=(floor(vec4(b))*(hi-lo)+clamp(fract(vec4(b))-lo,vec4(0.),hi-lo)-floor(vec4(a))*(hi-lo)-clamp(fract(vec4(a))-lo,vec4(0.),hi-lo))/w; cover=mix(cover,vec4(.12,.12,.26,0.),smoothstep(.28,.62,f)); /* before a rib is as narrow as two pixels */
        slope=vec2(cover.y-cover.x,1.-.6*(cover.x+cover.y)); diffuseColor.rgb*=1.-.55*cover.z-.22*(cover.x+cover.y); }`).replace("#include <normal_fragment_maps>",`#include <normal_fragment_maps>
      if (uAged.w>0.) normal=normalize(normal*slope.y+normalize(cross((viewMatrix*vec4(0.,1.,0.,0.)).xyz,normal))*sign(vO.z)*slope.x*.9);`)),H.dust&&(S=S.replace("#include <color_fragment>",`#include <color_fragment>
      if (uAged.y>0.) { float u=clamp(normalize(vNormal).y*.5+.5,0.,1.); float k=n3(vL*9.)*.5+n3(vL*31.)*.5; diffuseColor.rgb=mix(diffuseColor.rgb,vec3(.30,.20,.125),clamp(.18+.55*k*u,0.,1.)*uAged.y); }`)),H.grime&&(S=S.replace("#include <color_fragment>",`#include <color_fragment>
      if (uAged.z>0.) { float low=smoothstep(1.75,.95,vL.y)*(.45+.55*n3(vec3(vL.x*3.,vL.y*1.2,vL.z))); float run=smoothstep(.62,.95,n3(vec3(vL.x*9.,vL.y*.55,1.)))*.5; diffuseColor.rgb=mix(diffuseColor.rgb,diffuseColor.rgb*vec3(.72,.64,.55),clamp(low*.42+run*.07,0.,1.)*uAged.z); }`)),H.stain&&(S=S.replace("#include <color_fragment>",`#include <color_fragment>
      { float a=n3(vec3(vW.x*.16,vW.y*.5,vW.z*.5)),b=n3(vec3(vW.x*2.1,vW.y*.22,vW.z*2.1)),c=n3(vW*6.); diffuseColor.rgb*=mix(1.,.62+.46*a+.18*c-.26*smoothstep(.55,.95,b),uMore.y); }`)),(H.wave||H.rib||H.sheet)&&(S=S.replace("#include <color_fragment>",`#include <color_fragment>
 vec3 wide=fwidth(vL);`)),r&&!l?S=S.replace("#include <lights_fragment_begin>",Qr+`
      float day=fieldDay(vW); if (day>0.) {
      #include <lights_fragment_begin>`).replace("#include <lights_fragment_end>",es(!!n)).replace("#include <fog_fragment>",mt.fog_fragment.replace("airDepth(","day*airDepth(")):l||(S=S.replace("#include <lights_fragment_end>",`#include <lights_fragment_end>
      ${Jr(!!n)}${n?"reflectedLight.indirectDiffuse+=diffuseColor.rgb*roomLight(vL,normalize(vO)*faceDirection)*uStrip.z*vec3(1.,.98,.93);":""}`)),l&&(S=S.replace("#include <lights_fragment_begin>",Ji).replace("#include <lights_fragment_maps>","").replace("#include <lights_fragment_end>",`#include <lights_fragment_end>
      { float lit=roomLit(vL,fNl)*ROOM_LEVEL; reflectedLight.directDiffuse=vec3(0.); reflectedLight.directSpecular=vec3(0.);
        reflectedLight.indirectDiffuse=material.diffuseContribution*lit*fRoomTint+uSheen*lit*pow(1.-clamp(dot(normal,normalize(vViewPosition)),0.,1.),2.5);
        ${r?`if (fieldDay(vW)<1.) { vec3 white,shine,coat,n=inverseTransformDirection(normal,viewMatrix); fieldLamps(vW,n,n,0.,0.,white,shine,coat); /* the day comes with the second set of the room */
        reflectedLight.indirectDiffuse+=material.diffuseContribution*white*uStrip.w*uExposure*(1.-fieldDay(vW)); } totalEmissiveRadiance=heldGlow(totalEmissiveRadiance*uExposure);`:""} }`)),d&&(S=S.replace("#include <aomap_fragment>",os)),w.fragmentShader=S,s&&zr(w,H.fin,p,a,l),ct.push([...fe,w.vertexShader,w.fragmentShader])};let Pe="detailed:"+JSON.stringify(H);return(d||u)&&(p.defines={...p.defines,FALLEN:d?"uFallen":"1."}),p.customProgramCacheKey=()=>Pe,p}function tn({values:e,level:t,gain:o}){let a=new G({...e,fog:!1});return o!=null?a.color.multiplyScalar(o):(a.customProgramCacheKey=()=>"local-light",a.onBeforeCompile=n=>{n.uniforms.localGain=t,n.vertexShader=`varying vec3 vTestNormal,vTestPosition;
`+n.vertexShader.replace("#include <begin_vertex>",`
        #include <begin_vertex>
        vTestNormal=mat3(modelMatrix)*normal;
        vTestPosition=(modelMatrix*vec4(position,1.)).xyz;
      `),n.fragmentShader=`varying vec3 vTestNormal,vTestPosition; uniform float localGain;
`+n.fragmentShader.replace("#include <color_fragment>",`
        #include <color_fragment>
        vec3 normalTest=normalize(vTestNormal);
        vec3 reflection=reflect(normalize(vTestPosition-cameraPosition),normalTest);
        float gleam=1.-smoothstep(.02,.32,abs(reflection.y-.28));
        diffuseColor.rgb=localGain*(diffuseColor.rgb*(.75+.3*normalTest.y)+.071*gleam);
      `)}),a}var on=-4,rs=16;function an({field:e,side:t=Wa,name:o=""}){let a=new G({side:t,fog:!1,name:o});return a.customProgramCacheKey=()=>"far-field",a.onBeforeCompile=n=>{Object.assign(n.uniforms,e.uniforms),n.vertexShader=`attribute vec4 tone; varying vec3 vFieldAt,vFieldNormal,vTone; varying float vLux;
`+n.vertexShader.replace("#include <begin_vertex>",`
      #include <begin_vertex>
      vFieldAt=(modelMatrix*vec4(transformed,1.)).xyz; vFieldNormal=mat3(modelMatrix)*normal; vTone=tone.rgb*tone.rgb; vLux=exp2(tone.a*${rs.toFixed(1)}+${on.toFixed(1)})-${(2**on).toFixed(4)};`),n.fragmentShader=`varying vec3 vFieldAt,vFieldNormal,vTone; varying float vLux;
`+gt+n.fragmentShader.replace("#include <color_fragment>",`
      #include <color_fragment>
      {
        vec3 n=normalize(vFieldNormal)*(gl_FrontFacing?1.:-1.),white,shine,coat; fieldLight(vFieldAt,n,n,0.,0.,white,shine,coat);
        diffuseColor.rgb=vTone*(white+vLux*uUsed/3.14159)*uExposure;
      }`)},a}var ns=`varying vec3 vHall;
uniform float uGain; uniform vec4 uRow[8]; uniform vec4 uEnds; uniform vec4 uIsle[2];
uniform vec4 uStripA[16]; uniform vec4 uStripB[16]; uniform vec4 uWell[4]; uniform vec4 uReach;
float inWell(vec3 p,vec4 w,float reach){
  bool up=p.y>uRow[0].x+.1; float d=(p.x-w.x)*sign(w.y-w.x),o=up?1.6:.03;
  return w.z==w.w||d<-.02||d>(up?abs(w.y-w.x)+.1:reach)||p.z<w.z-o||p.z>w.w+o?-1.:max(d,0.);
}
float hallLight(vec3 p,vec3 n){
  float into=0.,s=0.; int at=-1;
  for(int i=0;i<4;i++){ float d=inWell(p,uWell[i],uReach[i]); if(d>=0.){ into=d; at=i; } }
  if(at>=0) for(int i=0;i<16;i++){
    vec4 a=uStripA[i]; if(a.w<=0.) break; if(int(uStripB[i].w)!=at) continue;
    vec3 u=uStripB[i].xyz-a.xyz,q=a.xyz-p; float l=length(u); u/=l; float t=-dot(q,u); vec3 L=q+u*t;
    float r=max(length(L),.2),v=.5*((l-t)/sqrt((l-t)*(l-t)+r*r)+t/sqrt(t*t+r*r));
    s+=a.w*v*(max(dot(n,L)/r,0.)/r+(.11+.30*max(-n.y,0.))/(1.+.10*r*r));
  }
  float on=0.;
  for(int j=0;j<2;j++){ vec4 q=uIsle[j]; if(q.w>0.) on=max(on,smoothstep(-.4,.4,p.z-q.x)*smoothstep(-.4,.4,q.y-p.z)); }
  float inX=smoothstep(-.4,0.,p.x-uEnds.x)*smoothstep(-.4,0.,uEnds.y-p.x),cut=1.-on*(1.-inX);
  // what floor and walls throw back, most of it at the ceiling: on the platforms only
  float e=.035+on*inX*(.09+.26*max(-n.y,0.)+.05*(1.-abs(n.y)));
  for(int i=0;i<8;i++){
    vec4 h=uRow[i]; if(h.z<=0.) continue;
    vec3 L=vec3(0.,h.x-p.y,h.y-p.z); float r=max(length(L),.15),a=uEnds.y-p.x,b=p.x-uEnds.x;
    float v=.5*(a/sqrt(a*a+r*r)+b/sqrt(b*b+r*r));
    for(int j=0;j<4;j++){
      vec4 q=uIsle[j/2]; float z=j%2==0?q.x:q.y; if(q.w<=0.) continue;
      if((h.y-z)*(p.z-z)<0.){ float t=(z-p.z)/(h.y-p.z),y=mix(p.y,h.x,t); v*=.5*smoothstep(1.15,1.45,y)*(1.-smoothstep(3.05,3.35,y)); }
    }
    e+=h.z*v*max(dot(n,L)/r,0.)*max(L.y/r,0.)/r*cut;
  }
  return at<0?e:e*exp(-into*.45)+s+.03;
}`;function rn({values:{through:e,...t},lamps:o,detail:a,dots:n}){let s=new Vt(t),r=oo(a);return e!==void 0&&he(s,{through:e,own:!0,behind:"0."}),n&&(Object.assign(s,{transparent:!0,depthWrite:!1}).userData.layer=pt.onGlass),s.onBeforeCompile=l=>{Object.assign(l.uniforms,o,r&&te(a),n&&ao(n)),l.vertexShader=(n?Ue.declare:"")+`varying vec3 vHall;
`+l.vertexShader.replace("#include <fog_vertex>",`#include <fog_vertex>
 vHall=(modelMatrix*vec4(transformed,1.)).xyz;`+(n?Ue.place:"")),l.fragmentShader=l.fragmentShader.replace("#include <common>",`#include <common>
`+ns+(r?xt(r):"")+(n?ro:"")).replace("#include <lights_fragment_end>",`#include <lights_fragment_end>
        float hallE=hallLight(vHall,inverseTransformDirection(normal,viewMatrix))*uGain;
        reflectedLight.directDiffuse=vec3(0.); reflectedLight.directSpecular=vec3(0.);
        reflectedLight.indirectDiffuse=diffuseColor.rgb*(1.-.45*metalnessFactor)*hallE;
        reflectedLight.indirectSpecular*=mix(1.,min(hallE/max(uGain,.001)*2.2,1.),.8);`),r&&(l.fragmentShader=l.fragmentShader.replace("#include <roughnessmap_fragment>",`#include <roughnessmap_fragment>
      { vec3 wornN=inverseTransformDirection(normalize(vNormal),viewMatrix)*(gl_FrontFacing?1.:-1.); worn(diffuseColor.rgb,roughnessFactor,vHall,wornN); }`)),e!==void 0&&(l.fragmentShader=l.fragmentShader.replace("#include <opaque_fragment>",`outgoingLight=reflectedLight.indirectDiffuse*diffuseColor.a*GLASS_HAZE+reflectedLight.indirectSpecular;
#include <opaque_fragment>`)),n&&(l.fragmentShader=l.fragmentShader.replace("#include <opaque_fragment>",`diffuseColor.a*=dotted();
#include <opaque_fragment>`))},s.customProgramCacheKey=()=>"hall:"+(e!==void 0)+r+!!n,s}var jc=new R,Kc=new R;var is=`attribute vec4 light,own; uniform mat4 uCab; uniform vec3 uLight[6]; uniform vec4 uRect[15]; uniform vec2 uShare;
varying vec3 vLit,vP,vN,vL; varying vec3 vMark;
`,ss=`#include <project_vertex>
  { vec3 turn=normal;
  #ifdef USE_BATCHING
    turn=mat3(batchingMatrix)*turn;
  #endif
  #ifdef USE_INSTANCING
    turn=mat3(instanceMatrix)*turn;
  #endif
  vL=position; vP=(uCab*mvPosition).xyz; vN=mat3(uCab)*(normalMatrix*turn);
  vec4 a=light*light; vec2 b=own.xy*own.xy;
  vLit=uLight[0]*a.x+uLight[1]*a.y+uLight[2]*a.z+uLight[3]*a.w+uLight[4]*b.x+uLight[5]*b.y;
  // how much of the windscreen is in sight: what comes from it over what would with nothing between
  vec3 to=uRect[0].xyz-vP,face=cross(uRect[1].xyz,uRect[2].xyz); float far=dot(to,to); to/=sqrt(far);
  float whole=4.*abs(dot(face,to))*max(dot(vN,to),.12)/(3.1416*far)*uRect[0].w; vMark=vec3(own.zw,min(1.,(a.x*uShare.x+a.y*uShare.y)/max(whole,1e-3))); }`,ls=`uniform mat4 uCab; uniform vec4 uRect[15]; uniform vec3 uFront[2],uAround; uniform float uScreen,uExposure; uniform vec2 uSurface; uniform vec4 uLook,uUnder; uniform vec3 uGlow;
uniform highp sampler3D uWear; varying vec3 vLit,vP,vN,vL; varying vec3 vMark;
float within(float x,float w) { return smoothstep(-1.-w,-1.+w,x)-smoothstep(1.-w,1.+w,x); }
// how much of a flat bright shape a surface mirrors along r: its edges are as soft as the lobe is wide there (a: GGX alpha)
float mirrored(int i,vec3 at,vec3 r,float a) { vec3 c=uRect[i].xyz,u=uRect[i+1].xyz,v=uRect[i+2].xyz,face=cross(u,v); float den=dot(r,face); if (abs(den)<1e-7) return 0.;
  float t=dot(c-at,face)/den; if (t<.004) return 0.; vec3 q=at+r*t-c; float y=dot(q,v)/dot(v,v),x=dot(q,u)/dot(u,u)/(1.+uRect[i+1].w*y),w=2.*a*t+.002; return within(x,w/length(u))*within(y,w/length(v)); }
`,cs=`#include <color_fragment>
  { vec3 n=normalize(vN)*(gl_FrontFacing?1.:-1.),eye=normalize(vP-uCab[3].xyz),base=diffuseColor.rgb; float rough=uSurface.y,metal=uSurface.x;
    // read by the place on the part itself; the block has its smaller copies, so what is finer than a pixel is read as its mean
    vec3 fine=texture(uWear,vL*uLook.y).rgb-.5; vec4 hand=texture(uWear,vL*.47+.3),wide=texture(uWear,vL.zxy*.085+.6);
    n=normalize(n+fine*uLook.x); float spots=hand.r*.6+wide.g*.4+wide.b*.5-.75;
    base*=1.+fine.r*uLook.x*1.2+(wide.r-.5)*.10; rough=clamp(rough*(1.+uLook.z*spots*1.6),.03,1.);
    float deep=1.-vMark.x,rub=smoothstep(.22,.60,vMark.y+(hand.g-.5)*.7)*uUnder.a; base*=1.-uLook.w*(.55*deep+.12*max(0.,wide.a-.5)); base=mix(base,uUnder.rgb,rub);
    // dust: a thin pale film on what looks up, more where nobody wipes: along the feet of things
    float dust=uLook.w*max(0.,normalize(vN).y)*(1.-rub)*clamp(.05+.35*deep+.5*(wide.r-.45),0.,.3)*(.7+.6*fine.g); base=mix(base,vec3(.30,.29,.27),dust); rough=mix(rough,.9,dust); rough=mix(rough,.42,rub);
    vec3 r=reflect(eye,n),f0=mix(vec3(.04),base,metal); float a=max(.02,rough*rough),c=clamp(-dot(n,eye),0.,1.);
    vec3 mirror=f0+(max(vec3(1.-rough),f0)-f0)*pow(1.-c,5.); float win=mirrored(0,vP,r,a)*vMark.z,screens=0.;
    for (int i=3;i<15;i+=3) screens+=mirrored(i,vP,r,a)*uRect[i].w*step(0.,-dot(r,cross(uRect[i+1].xyz,uRect[i+2].xyz)));
    vec3 seen=mix(uFront[1],uFront[0],clamp(.5+r.y*4.,0.,1.))*uRect[0].w*win+uScreen*screens+uAround*(1.-win)*(1.-.7*deep);
    vec3 e=uGlow*uExposure; ownLight=e*min(1.,1.5/max(max(e.r,max(e.g,e.b)),1e-4)); diffuseColor.rgb=base*(1.-metal)*vLit+mirror*seen+ownLight; }`;function sn({rows:e,...t}){if(!e)return nn(t);let o=a=>n=>n.userData.own[a].value;return co(e.map(a=>nn({...t,...a,values:{...t.values,...a.values}})),{diffuse:["vec3",a=>a.color],opacity:["float",a=>a.opacity],uSurface:["vec2",o("uSurface")],uGlow:["vec3",o("uGlow")],uLook:["vec4",o("uLook")],uUnder:["vec4",o("uUnder")]})}function nn({values:e,metalness:t=0,roughness:o=.5,look:a={},glow:n=null,cab:s,field:r}){let l=new G({...e,fog:!1}),i=new Re(a.under??"#8a8a88"),c=new Re(n??0),u=l.userData.own={uSurface:{value:new O(t,o)},uGlow:{value:new R(c.r,c.g,c.b)},uLook:{value:new g(a.grain??0,1/(64*(a.size??.002)),a.grease??0,a.dirt??0)},uUnder:{value:new g(i.r,i.g,i.b,a.worn??0)}};return l.customProgramCacheKey=()=>"cab",l.onBeforeCompile=f=>{Object.assign(f.uniforms,s.uniforms,te({}),{uExposure:r.uniforms.uExposure,uShare:{value:new O(s.max[0],s.max[1])}},u),f.vertexShader=is+f.vertexShader.replace("#include <project_vertex>",ss),f.fragmentShader=ls+f.fragmentShader.replace("#include <color_fragment>",cs)},l.onBeforeRender=s.ask,l}var us=new Map([["unlit",G],["diffuse",lr],["pbr",Vt],["physical",jt],["line",ar],["depth",cr],["points",rr],["sprite",tr]]);function au(e,t={}){let o=e==="detailed"?en:e==="local-light"?tn:e==="lamp-field"?Xr:e==="far-field"?an:e==="hall"?rn:e==="cab"?sn:null,a=o??us.get(e);if(!a)throw new Error("Unknown material kind "+e);for(let c of["onBeforeCompile","customProgramCacheKey","fragmentShader","vertexShader"])if(Object.hasOwn(t,c)||Object.hasOwn(t.values??{},c))throw new Error("Program hooks belong to the renderer: "+c);if(o)return o(t);let{through:n,skyTold:s,skyNarrow:r,...l}=t,i=new a(l);return s&&(i.defines={...i.defines,SKY_TOLD:""}),r&&(i.defines={...i.defines,SKY_NARROW:""}),(e==="unlit"||e==="sprite")&&(i.defines={...i.defines,SHINES:""}),n===void 0?i:he(i,{through:n})}var ln={sun:[-.4917,.743,.454],rot:.21388,gain:[.835187,.796111,.738311],skyCurve:[1,16,.3],sunE:[3.8205,3.6657,3.1102],skyUp:[.9941,1.1091,1.5218],sh:[[.5406,.6077,.8296],[.4857,.5419,.7436],[.1528,.1838,.2509],[-.1577,-.184,-.2413],[-.1671,-.1889,-.2495],[.1574,.1871,.2608],[-.0703,-.0604,-.0572],[-.0968,-.1129,-.1551],[-.0345,-.0284,-.0339]],hazeSun:[.5665,.6418,.7979],hazeAway:[.2347,.2547,.3261]},cn={sun:[-.3202,.9,.2957],rot:-.125964,gain:[2.031618,2.140138,2.135629],skyCurve:[1,4,.3],sunE:[0,0,0],skyUp:[3.5376,3.8327,4.3617],sh:[[1.7662,1.9019,2.1396],[1.7285,1.8727,2.1311],[-.0113,-.0122,-.0157],[-.1005,-.107,-.1243],[-.0695,-.0752,-.0989],[.0229,.0244,.0216],[-.1938,-.2212,-.2726],[-.0146,-.0136,-.0143],[-.3407,-.3856,-.4748]],hazeSun:[.7979,.8383,.9005],hazeAway:[.6834,.7249,.7924]};var fs=!globalThis.process?.versions?.node,We=ln,uo=1.05,ze={...We,skyUp:We.skyUp.map((e,t)=>t===1?e*uo:e),sh:We.sh.map(e=>e.map((t,o)=>o===1?t*uo:t)),sunE:We.sunE.map((e,t)=>t===1?e-We.skyUp[1]*(uo-1)/We.sun[1]:e)},dn=new URLSearchParams(globalThis.location?.search).get("weather")??(fs?"overcast":"clear"),Te=dn==="overcast",je=dn==="cloud",T=Te||je,fu=e=>e>0||T,hn=(e=>e?e==="live":!Te)(new URLSearchParams(globalThis.location?.search).get("mirror")),ds=[.86,.9,.97],hs=e=>ds.map(t=>e*t),mn=hs(0);function ms(){let e=[.4,.39,.36],t=[.84,.81,.75],o=[],a=[Math.sqrt(Math.PI),Math.sqrt(3*Math.PI)/2];ht.getBasisAt(new R(...ze.sun).normalize(),o);let n=ze.sh.map((l,i)=>l.map((c,u)=>{let f=i===0?1:i<4?.94:.83;return c*1.18+(a[i]||0)*e[u]+o[i]*f*t[u]})),r=new ht().fromArray(n.flat()).getIrradianceAt(new R(0,1,0),new R).toArray();return{...ze,sunE:mn,skyUp:r,sh:n}}var q=je?ms():Te?{...cn,sun:ze.sun,sunE:mn}:ze,V=q,na=2e4,yt=3.912/na-135e-7,ia=new R(...V.sun),oe=e=>`vec3(${e.map(t=>t.toFixed(4)).join(",")})`,j=(...e)=>({...e,length:e.length}),wt=new A(new Uint8Array([120,150,190,255]),1,1);wt.colorSpace=qo;wt.needsUpdate=!0;var Et=je?j(wt,wt):j(wt),me=new Float32Array(8);me[4]=1;var fo={a:1.5,white:6,grey:.18,colour:1},pn=(e,t,o)=>{let a=t**e,n=.18**e,s=(a-n/o)/(a-n);return{a:e,b:s,c:a-s*a}},{a:ho,b:ps,c:vs}=pn(fo.a,fo.white,fo.grey),un=pn(...V.skyCurve),W=e=>e.toFixed(5),fn=.18**ho*(1/fo.grey-1),bt=`
vec3 filmOf(vec3 x){ x=pow(max(x,vec3(0.)),vec3(${W(ho)})); return min(x/(${W(ps)}*x+${W(vs)}),vec3(1.)); }
vec3 keepOf(vec3 x){ x=pow(max(x,vec3(0.)),vec3(${W(ho)})); return x/(x+${W(fn)}); }
vec3 lightOf(vec3 y){ y=clamp(y,0.,.9993); return pow(${W(fn)}*y/(1.-y),vec3(${W(1/ho)})); }
vec3 skyOf(vec3 y){ y=min(y,vec3(.992)); return ${W(un.c)}*y/(1.-${W(un.b)}*y); }
vec3 encode(vec3 x){ return mix(x*12.92,1.055*pow(max(x,vec3(1e-5)),vec3(1./2.4))-.055,step(vec3(.0031308),x)); }
vec3 decode(vec3 x){ return mix(x/12.92,pow((max(x,vec3(0.))+.055)/1.055,vec3(2.4)),step(vec3(.04045),x)); }
`,sa=`uniform vec4 uView[2]; float exposed(){ return uView[1].x; } float coneLight(){ return uView[1].y; }
`,xs=[.2126,.7152,.0722].reduce((e,t,o)=>e+t*(V.skyUp[o]+V.sunE[o]*V.sun[1])/Math.PI,0),mo=`${bt}
#define OUTDOORS (${(.18*xs).toFixed(4)}*mix(1.,.026,NIGHT))
${br}vec3 stored(vec3 x){ return encode(keepOf(x*exposed())); }
vec3 finish(vec3 x){ return stored(rods(x)); }
`,du=`vec3 print(vec3 x){ vec3 y=min(x,vec3(12.)); float m=max(y.r,max(y.g,y.b)),own=1.-min(y.r,min(y.g,y.b))/max(m,1e-4); return encode(mix(filmOf(x),filmOf(vec3(m))*y/max(m,1e-4),smoothstep(1.,4.,m)*smoothstep(.75,.95,own))); }
`,gs=3.912/6e4-135e-7,ws=[58e-7,135e-7,331e-7],vn=.93*yt,Ve=Te?V:ze,ys=Ve.sh[0].map((e,t)=>e/(2*Math.sqrt(Math.PI))+[.13,.14,.11][t]*(Ve.sunE[t]*Ve.sun[1]+Ve.skyUp[t])/(2*Math.PI)),la=e=>ws.map((t,o)=>e(t,o)/(t+yt)),Es=la((e,t)=>(e+vn)*ys[t]),bs=la((e,t)=>e*3/(16*Math.PI)*Ve.sunE[t]),Rs=la((e,t)=>vn*Ve.sunE[t]/(4*Math.PI)),po=`
${T?"#define DIFFUSE_ONLY":""}
vec3 airOf(vec3 d){ float c=dot(normalize(d),${oe(V.sun)}),f=1.4624-1.36*c; // the light a ray ends in. The haze scatters by Henyey and Greenstein with g .68, that of the air of cities (Dubovik 2002)
  return mix(${oe(Es)}+${oe(bs)}*(1.+c*c)+${oe(Rs)}*.5376/(f*sqrt(f)),vec3(.025,.021,.023),NIGHT); }
vec3 airDepth(float d){ return 1.-exp(-d*(vec3(5.8e-6,13.5e-6,33.1e-6)+${yt.toExponential(4)})); } // a day with SIGHT of sight (KAIST: 20 km): 3.912 / SIGHT in all, of which the air itself takes more blue than red
float airFall(float a,float b,float H){ float x=max(a,0.)/H,y=max(b,0.)/H; return abs(x-y)<1e-3?exp(-.5*(x+y)):(exp(-x)-exp(-y))/(y-x); } // mean density of a layer that thins as exp(-height/H), between two heights above the ground (1 on the ground)
vec3 airDepth(float d,float y0,float y1){ float g=45.,r=airFall(y0-g,y1-g,8000.),m=airFall(y0-g,y1-g,1200.); return 1.-exp(-d*(vec3(5.8e-6,13.5e-6,33.1e-6)*r+${yt.toExponential(4)}*m)); } // the same two parts with height: the air itself thins over 8 km, the haze over 1.2 km (Bruneton and Neyret 2008). Seen from above, the haze is thin; along the ground nothing changes
`,ca=ze.skyUp.map((e,t)=>e/V.skyUp[t]),ua=`uniform sampler2D uPicture[${je?2:1}];
/* The sky is the farthest thing there is, and the same air lies in front of it as in front of a mountain: along a ray that leaves upwards the haze thins as exp(-height / 1.2 km),
   so its whole depth is haze x 1.2 km / sin(elevation). But the photograph was taken through air of its own. Its lowest degrees are the ground haze of that place alone, dim and pink
   (green .62 towards the sun, .25 beside, .21 away, .35 at ten degrees; airOf has .57, .35, .34 at 40 km of sight): there our air takes its place, all of it at one degree, none from seven on. Above, only the haze this day has more than that one is laid over it (until 2026-12-23 all of it was, a second time:
   grey clouds and a pale zenith). PHOTO: the sight on the day of the photograph, 60 km, a dry clear afternoon; read off how fast its clear sky darkens upwards, to about a third */
float skyAir(float y){ return 1.-smoothstep(.018,.125,y)*exp(-${((Te?4e-6:Math.max(yt-gs,4e-6))*1200).toFixed(4)}*exp(-max(cameraPosition.y-45.,0.)/1200.)/max(y,.004)); }
vec3 skyAt(vec3 d,float level){ float e=asin(clamp(d.y,-1.,1.)); vec2 u=vec2(atan(d.z,d.x)/6.2831853+${W(V.rot)},1.-(.5-max(e,.012)/3.14159265)/.53125); vec3 s=skyOf(textureLod(uPicture[0],u,${Go?`max(level-${Go}.,0.)`:"level"}).rgb)${Te?"":`*vec3(1.,${uo.toFixed(2)},1.)`}; // the light the photographed sky really had
  ${je?`
  vec3 sun=normalize(${oe(V.sun)}),east=normalize(cross(sun,vec3(0.,1.,0.)));
  float facing=dot(d,sun);
  if(facing>.86){
    vec2 p=vec2(dot(d,east),dot(d,cross(east,sun)))/(.54*facing);
    vec4 layer=textureLod(uPicture[1],clamp(p*.5+.5,0.,1.),max(0.,level-1.4));
    float halo=smoothstep(.86,.985,facing);
    s=mix(s,vec3(1.6,1.62,1.7),.24*halo);
    s=s*(1.-layer.a)+4.*layer.rgb;
  }`:""}
  s*=mix(vec3(1.),vec3(${[.02,.028,.052].map((e,t)=>(e*ca[t]).toFixed(4)).join()}),NIGHT); return mix(s,airOf(d),skyAir(d.y)); }
`;async function hu(e,t){let o=`/cars/_/world/light/${Te?"overcast":"sky"}.jpg`,a=await gr(o,"sky-up",{later:2,wrapT:It}),n=a??new Ja(await createImageBitmap(await(await fetch(xr(o))).blob(),{colorSpaceConversion:"none",imageOrientation:"flipY"}));a||wr(Object.assign(n,{flipY:!1,colorSpace:qo,wrapS:J,minFilter:Nt})),je&&(Et[1]=(await import("./part-LC4VXSUJ.js")).sunCloud(e)),n.source.dataReady&&(n.needsUpdate=!0,e.initTexture(n)),Et[0]=n,t()}var vo=new Se(new Be().setAttribute("position",new U(new Float32Array([-1,-1,1,3,-1,1,-1,3,1]),3)),new Wt({uniforms:{uPicture:{value:Et},uView:{value:me}},depthWrite:!1,fog:!1,vertexShader:`varying vec3 d; void main(){ vec4 v=inverse(projectionMatrix)*vec4(position.xy,.5,1.); d=(vec4(v.xyz/v.w,0.)*viewMatrix).xyz;
#ifdef USE_REVERSED_DEPTH_BUFFER
 gl_Position=vec4(position.xy,0.,1.);
#else
 gl_Position=vec4(position.xy,1.,1.);
#endif
 }`,fragmentShader:`varying vec3 d; ${sa}#define NIGHT uView[0].w
${mo}${po}${ua} void main(){ vec3 n=normalize(d); gl_FragColor=vec4(finish(skyAt(n,max(0.,log2(length(fwidth(n))*1304.)))),uView[0].x); }`}));vo.frustumCulled=!1;vo.renderOrder=1e6;vo.raycast=()=>{};vo.name="sky";var Rt=new Float32Array(16);function vu(e){if(!e){Rt[3]=Rt[7]=0;return}let{at:t,along:o,half:a=.65,low:n=1,high:s=0,edge:r=-.01,kerb:l=.268,wide:i=1,power:c=1}=e,u=Math.hypot(o[0],o[2])||1;if(![...t,...o,a,n,s,r,l,i,c].every(Number.isFinite)||!(i>0))throw Error("headlight: "+JSON.stringify(e));Rt.set([...t,n,...o,s,-o[2]/u,0,o[0]/u,a,r,l,1/(i*i),c])}var xn=`
uniform vec4 uBeam[4];
#define beamOn() (NIGHT>0.&&uBeam[0].w+uBeam[1].w>0.)
vec3 headBeam(vec3 P,vec3 n){ vec3 d=P-uBeam[0].xyz; float f=dot(d,uBeam[1].xyz); if(f<.15||f>260.) return vec3(0.);
  vec3 up=cross(uBeam[2].xyz,uBeam[1].xyz); float s=dot(d,uBeam[2].xyz),v=dot(d,up)/f,x=sign(s)*max(0.,abs(s)-uBeam[2].w)/f,edge=uBeam[3].x+uBeam[3].y*clamp(x,0.,.14),xx=x*x*uBeam[3].z,w=v-edge,r2=dot(d,d),r=sqrt(r2);
  float low=1.4*(smoothstep(.012,-.03,w)*(exp(min(w,0.)*9.-xx*9.)+.35*exp(min(w,0.)*2.5-xx*2.2))+.03*exp(-xx*3.-v*v*30.))*smoothstep(180.,90.,f)/(r2*.06+6.*r+70.);
  float high=(3.2*exp(-(xx+v*v)*45.)+1.1*exp(-(xx*3.+v*v*14.)))*smoothstep(260.,140.,f)/(r2*.02+5.*r+70.);
  float facing=max(-dot(n,d)/r,0.),e=(uBeam[0].w*low+uBeam[1].w*high)*smoothstep(0.,7.,f)*(.35*facing+.65*sqrt(facing))*uBeam[3].w*480.;
  return vec3(1.,.95,.87)*e/(1.+.3*e); }
`;var go=4,St=5,gn=7;var Ss=new WeakMap;function zs(e,t,o,a){return!e.isMesh||e.isSkinnedMesh||e.morphTargetInfluences||!t.attributes.position||Array.isArray(o)||o.displacementMap||o.alphaTest||o.alphaMap||o.alphaHash||o.clipShadows?!1:a?a.before===e.onBeforeShadow&&a.after===e.onAfterShadow&&a.depth===e.customDepthMaterial:!e.isBatchedMesh&&!t.isInstancedBufferGeometry&&!e.customDepthMaterial&&e.onBeforeShadow===dt.prototype.onBeforeShadow&&e.onAfterShadow===dt.prototype.onAfterShadow}var fa=[];function wn(e){let t=0,o=!1;for(let a of fa){let n=a.deref();if(!n||(fa[t++]=a,o||!n.visible||n.count===0))continue;let s=n.parent;for(;s&&s!==e&&s.visible;)s=s.parent;o=s===e}return fa.length=t,o}var xo=class{constructor(){this.last=[],this.record=t=>{if(!this.valid||!t.castShadow||!(t.layers.mask&this.mask))return;let o=t.geometry,a=t.material,n=Ss.get(t);if(!zs(t,o,a,n)){this.valid=!1;return}n?.changes?.(this.frustum)&&(this.same=!1);let s=o.attributes.position,r=o.index,l=t.instanceMatrix??t._matricesTexture,i=this.last[this.n++]??={world:new de};(i.mesh!==t||i.g!==o||i.p!==s||i.v!==s.version||i.ix!==r||i.iv!==r?.version||i.instances!==l||i.rev!==l?.version||i.count!==(t.count??o.instanceCount)||i.begin!==o.drawRange.start||i.length!==o.drawRange.count||i.visible!==a.visible||i.side!==(a.shadowSide??a.side)||i.wireframe!==a.wireframe||i.cull!==t.frustumCulled||!i.world.equals(t.matrixWorld))&&(this.same=!1,i.mesh=t,i.g=o,i.p=s,i.v=s.version,i.ix=r,i.iv=r?.version,i.instances=l,i.rev=l?.version,i.count=t.count??o.instanceCount,i.begin=o.drawRange.start,i.length=o.drawRange.count,i.visible=a.visible,i.side=a.shadowSide??a.side,i.wireframe=a.wireframe,i.cull=t.frustumCulled,i.world.copy(t.matrixWorld))}}reset(){this.last.length=0,this.valid=!1}unchanged(t,o,a=null){let n=1<<o;return this.same=this.valid&&n===this.mask,this.mask=n,this.frustum=a,this.valid=!0,this.n=0,t.traverseVisible(this.record),this.valid?(this.last.length!==this.n&&(this.same=!1),this.last.length=this.n,!!this.same):(this.reset(),!1)}};var ga={};Mi(ga,{DEEP:()=>Ls,PATIENCE:()=>yn,View:()=>Eo,WIDE:()=>En,WIDER:()=>bn,ask:()=>xa,casting:()=>Ts,due:()=>va,since:()=>Ke,sizes:()=>pa,stir:()=>Tt,throws:()=>Fs});var yo={on:!1},zt=16,N=192,wo={sky:24,far:6},da={sky:N/wo.sky,far:N/wo.far},ha={sky:[220,320],far:[900,1300]};var Ts=yo.on&&!T,yn=[0,.5,2],Ls=4096,En=1e3,bn=2.5,pa=(e,t=[])=>(t[0]=e,t[1]=Math.min(5*e,700),t[2]=Math.max(En,bn*t[1]),t),As=0,Eo=class{constructor(){this.place=0,this.R=0,this.cell=0,this.small=!1}set(t,o,a,n,s,r){return this.R===n&&this.x===o&&this.y===a&&this.cell===s&&this.small===r?this:(Object.assign(this,{axes:t,x:o,y:a,R:n,cell:s,small:r,place:++As}),this)}holds(t,o,a,n){let{axes:{r:s,u:r},R:l}=this;return Math.abs(s.x*t+s.y*o+s.z*a-this.x)<l+n&&Math.abs(r.x*t+r.y*o+r.z*a-this.y)<l+n}sees({min:t,max:o}){if(!(o.x>=t.x))return!1;let{axes:{r:a,u:n},R:s}=this,r=(t.x+o.x)/2,l=(t.y+o.y)/2,i=(t.z+o.z)/2,c=(o.x-t.x)/2,u=(o.y-t.y)/2,f=(o.z-t.z)/2;return Math.abs(a.x*r+a.y*l+a.z*i-this.x)<s+Math.abs(a.x)*c+Math.abs(a.y)*u+Math.abs(a.z)*f&&Math.abs(n.x*r+n.y*l+n.z*i-this.y)<s+Math.abs(n.x)*c+Math.abs(n.y)*u+Math.abs(n.z)*f}};function va(e,t,o,a,n,s=[]){s.length=0,s.late=!1;let r=-1,l=i=>{let c=e[i],u=t[i];return c.x!==u.x||c.y!==u.y||c.ex!==u.ex||c.ez!==u.ez};for(let i=0;i<3;i++){let c=e[i],u=t[i];(!c||c.z!==u.z||c.R!==u.R||Math.abs(c.x-u.x)>=u.R||Math.abs(c.y-u.y)>=u.R)&&s.push(i)}if(!s.length&&!n){for(let i=0;i<3&&r<0;i++)l(i)&&(r=i);for(let i=0;i<3&&r<0;i++)a-o[i]>=yn[i]&&(r=i);r>=0&&s.push(r)}for(let i=0;i<3;i++)!s.includes(i)&&(l(i)||o[i]<1/0)&&(s.late=!0);return s}var Rn=[0,1,2].map(()=>new Eo),ma=new Set,Ke=[1/0,1/0,1/0],Fs=e=>(ma.add(e),Tt(),()=>{ma.delete(e),Tt()});function Tt(e=null,t=1/0){for(let o=0;o<3;o++){let a=Rn[o];a.place&&Ke[o]===1/0&&t>a.cell/2&&(!e||a.sees(e))&&(Ke[o]=I.picture)}}function xa(e,t,o,a,n,s,r){let l=Rn[e].set(t,o,a,n,s,r);Ke[e]=1/0;for(let i of ma)i.cast(l)}function Sn(e){let t=e.whole??e,o=Math.ceil(Math.max(t.nx,t.nz)/1100);if(o<=1)return e;let a=c=>(o-Math.round(c/e.c)%o)%o,n=a(e.x0-t.x0),s=a(e.z0-t.z0),r=Math.ceil((e.nx-n)/o),l=Math.ceil((e.nz-s)/o),i=new Float32Array(r*l);for(let c=0;c<l;c++)for(let u=0;u<r;u++)i[c*r+u]=e.h[(s+c*o)*e.nx+n+u*o];return{...e,x0:e.x0+n*e.c,z0:e.z0+s*e.c,nx:r,nz:l,c:e.c*o,h:i}}var bo="vec3 lampLight(vec3 P,vec3 n,float h){ vec3 t=lampsOver(P.xz+n.xz*1.4); return t*t*4.*(n.y>0.?mix(.5,1.,n.y):mix(.5,.1,-n.y))*smoothstep(12.,4.,h); }";function Ms([e,t,o,,,,a],{x0:n,z0:s,nx:r,nz:l,c:i},c,u){let f=Math.max(2,t-c(e,o)),m=4.2*f,d=Math.max(0,Math.floor((e-m-n)/i)),h=Math.min(r-1,Math.ceil((e+m-n)/i)),p=Math.max(0,Math.floor((o-m-s)/i)),v=Math.min(l-1,Math.ceil((o+m-s)/i)),y=2.6*a*Math.min(1,60/(f*f)+.35);for(let E=p;E<=v;E++)for(let b=d;b<=h;b++){let k=n+(b+.5)*i,x=s+(E+.5)*i,Q=Math.hypot(k-e,x-o);if(Q>=m)continue;let ce=Math.max(1.5,t-c(k,x)),ye=Q/(1.15*ce);u(E*r+b,y/(1+ye*ye)**1.5*(1-(Q/m)**4))}}var ks=e=>(t,o)=>e.h[Math.max(0,Math.min(e.nz-1,Math.round((o-e.z0)/e.c)))*e.nx+Math.max(0,Math.min(e.nx-1,Math.round((t-e.x0)/e.c)))],Hs=e=>({x0:e.x0-e.c/2,z0:e.z0-e.c/2,nx:2*e.nx,nz:2*e.nz,c:e.c/2}),Cs=e=>Math.min(255,Math.sqrt(Math.max(0,e)/4)*255+.5);function zn(e,t){let o=Hs(e),a=o.nx*o.nz,n=new Float32Array(3*a),s=ks(e);for(let l of t)Ms(l,o,s,(i,c)=>{for(let u=0;u<3;u++)n[3*i+u]+=c*l[3+u]});let r=new Uint8Array(4*a);for(let l=0;l<a;l++)for(let i=0;i<3;i++)r[4*l+i]=Cs(n[3*l+i]);return{nx:o.nx,nz:o.nz,px:r}}var wa=128,ya=(e,t,o)=>(e.source.dataReady=!1,Object.assign(e,{format:t,type:o,minFilter:L,magFilter:L,wrapS:J,wrapT:J,generateMipmaps:!1,unpackAlignment:1,needsUpdate:!0})),An=ya(new ee(null,N,N,2*zt),P,ut),Ea=ya(new Bo(null,N,N,2),ft,be),ba=ya(new Bo(null,2*N,2*N,2),P,ut),ku=N*N*(2*zt*4+8+32),Ra=new Float32Array([0,0,1/(wa*da.sky),1/(wa*da.far),0,0,0,0]);var Hu=new ee(null,1,1,1),Cu=new R;var Ds=new Map;function Fn(e,t){let o=null,a=1/0;for(let n of Ds.values()){if(n.c>=a)continue;let s=Math.round((e-n.x0)/n.c),r=Math.round((t-n.z0)/n.c);s>=0&&r>=0&&s<n.nx&&r<n.nz&&(o=n.h[r*n.nx+s],a=n.c)}return o}var pe=e=>e.toFixed(5),Tn=Object.fromEntries(Object.entries(wo).map(([e,t])=>[e,wa/t])),Xe=e=>`1.-smoothstep(${pe(ha[e][0])},${pe(ha[e][1])},away)`,Ps=e=>`(clamp(layerOf(h),${pe(.5/zt)},${pe(1-.5/zt)})+${pe(e)})*.5`,Ln=(e,t)=>`if(w>0.){ vec3 q=P+n*vec3(${pe(Tn[e])},1.3,${pe(Tn[e])}); vec2 u=(q.xz-uBox.xy)*uBox.${"zw"[t]}; vec2 g=textureLod(uFloor[0],vec3(u,${pe(t)}),0.).rg; if(g.y>0.){ float h=q.y-g.x/g.y-60.; v+=w*textureLod(uField[0],vec3(u,${Ps(t)}),0.); high+=w*g.y*h; had+=w*g.y; } }`,Mn=`/* what the lamps give the ground there, as its root (lamp-map.js) */
vec3 lampsOver(vec2 at){ float away=distance(at,cameraPosition.xz); vec4 t=(${Xe("sky")})*textureLod(uLamp[0],vec3((at-uBox.xy)*uBox.z,0.),0.); return t.rgb+(1.-t.a)*(${Xe("far")})*textureLod(uLamp[0],vec3((at-uBox.xy)*uBox.w,1.),0.).rgb; }
`,kn=`
/* the sky at a point beside a surface: its share by direction (light.js settle), and how high it lies above the ground. What of the ground lies in the sun nobody has worked out: these cells are made under cloud */
vec4 skyOver(vec3 P,vec3 n,out float high,out float sunny){ float away=distance(P.xz,cameraPosition.xz),had=0.; high=0.; sunny=1.; vec4 v=vec4(0.);
  { float w=${Xe("sky")}; ${Ln("sky",0)} }
  { float w=(1.-had)*(${Xe("far")}); ${Ln("far",1)} }
  high+=(1.-had)*9.; return v+(1.-had)*vec4(.5,1.,.5,1.); }
${Mn}`,Du={uniforms:e=>({uBox:{value:Ra},uFloor:{value:e(Ea)},uLamp:{value:e(ba)}}),GLSL:`uniform vec4 uBox[2]; uniform sampler2DArray uFloor[1],uLamp[1];
#define uBox uBox[0]
${Mn}
${bo}
vec3 lampsAt(vec3 P,vec3 n){ if(NIGHT<=0.) return vec3(0.); float away=distance(P.xz,cameraPosition.xz); vec2 g=(${Xe("sky")})*textureLod(uFloor[0],vec3((P.xz-uBox.xy)*uBox.z,0.),0.).rg; g+=(1.-g.y)*(${Xe("far")})*textureLod(uFloor[0],vec3((P.xz-uBox.xy)*uBox.w,1.),0.).rg; return lampLight(P,n,g.y>0.?P.y-g.x/g.y-60.:9.)*NIGHT; }
`};var qs=T?24:64,Qe=qs;var C=yo.on,Y=16,Xn=15/Math.log2(61),Yn=e=>e.toFixed(5),ne=R,Je=e=>`vec3(${e.toArray().map(t=>t.toFixed(9)).join(",")})`,Hn=3,To=new $e,Zn=new fr,xe=new No;To.matrixWorldAutoUpdate=!1;Zn.layers.set(9);xe.layers.set(9);xe.castShadow=!0;xe.matrixAutoUpdate=!1;var _s=new _e(1,1,{depthBuffer:!1}),Qn=e=>{let t=new ne(0,1,0).cross(e).normalize();return{d:e,r:t,u:new ne().crossVectors(e,t)}};function Mt(e){let t=new _e(e,e,{format:Oo});return t.depthTexture=new ir(e,e,Ya),Object.assign(t.depthTexture,{format:Za,compareFunction:Ut,minFilter:L,magFilter:L}),t}var Ma=!0,Vu=e=>{Ma=!!e},ka=!1,Jn=e=>ka=!!e.capabilities.reversedDepthBuffer;function Ca(e,t,o,a,n,s,r,l,i,c,u=[0,0],f=!1){o.depthTexture.compareFunction=Jn(e)?_o:Ut;let m=xe.shadow,d=m.camera;d.layers.set(c?St:go),f&&d.layers.enable(gn),m.map=o,m.mapSize.set(o.width,o.height),m.updateMatrices=()=>{d.position.copy(a.r).multiplyScalar(n).addScaledVector(a.u,s).addScaledVector(a.d,i),d.quaternion.setFromRotationMatrix(new de().makeBasis(a.r,a.u,a.d)),Object.assign(d,{left:-r,right:r,top:r,bottom:-r,near:0,far:i-l}),d.updateProjectionMatrix(),d.projectionMatrix.elements[8]-=u[0]/r,d.projectionMatrix.elements[9]-=u[1]/r,d.projectionMatrixInverse.copy(d.projectionMatrix).invert(),d.updateMatrixWorld(),m._updateMatrix(d,m.matrix,m.getFrustum())},To.children=[xe,...t.children];let h=e.getRenderTarget();e.setRenderTarget(_s),e.render(To,Zn),e.setRenderTarget(h)}function ju(e,t){if(T)return;let o=Mt(2),a=e.getRenderTarget(),n=xe.shadow.map;try{for(let s of t)s.layers.enable(St);Ca(e,{children:t},o,M,0,0,1,-1,1,!0)}finally{To.children=[],xe.shadow.map=n,e.setRenderTarget(a),o.dispose()}}var Ft=Yt.shadow,Ae=T?j():j(Mt(1),Mt(1),Mt(1)),Da=new Float32Array(12),$=new Float32Array([0,1,0,0]),ei=C?Ra:new Float32Array([0,0,1,1,1.3,1.3,1.3,0]),Sa=(e,t,o,a,n)=>{let s=a?new er(t,o,a,n):new _e(t,o,n);return s.texture.wrapR=It,s},Cn={minFilter:L,magFilter:L,depthBuffer:!1},ti=new ee(new Uint8Array([128,255,128,255]),1,1,1),oi=new A(new Float32Array([-1e3,1]),1,1,ft,B);ti.needsUpdate=oi.needsUpdate=!0;var Pa=new A(new Uint8Array(4),1,1);Pa.needsUpdate=!0;var zo=j(C?ba:Pa),ai=T?j():j(...[0,1,2].map(e=>Ae[e].depthTexture)),Ct=j(C?An:ti),kt=j(C?Ea:oi),$s=new Float32Array(4),Bs={uShadow:ai,uLevel:Da,uRange:$,uBox:ei,uField:Ct,uFloor:kt,uLamp:zo,uPicture:Et,uJitter:$s,uView:me,uBeam:Rt};for(let e of["lambert","phong","standard","physical","toon"])for(let[t,o]of Object.entries(Bs))Ie[e].uniforms[t]={value:o};var M=Qn(ia.clone().normalize()),Is=q.sunE.map(e=>e*q.sun[1]),D=mt,Ns=`float layerOf(float h){ return (log2(1.+max(h,0.)/1.5)*${Yn(Xn)}+.5)/${Y}.; }`,Us=`
vec4 skyOver(vec3 P,vec3 n,out float high,out float sunny){ vec3 q=P+n*skyStep(); vec2 u=(q.xz-uBox.xy)*uBox.zw,g=texture(uFloor[0],u).rg; high=q.y-g.x-60.; sunny=g.y; return texture(uField[0],vec3(u,layerOf(high))); }
vec3 lampsOver(vec2 at){ return texture(uLamp[0],(at-uBox.xy)*uBox.zw).rgb; }
`,Gs=e=>`float sun${e}(vec3 p,float k){ vec2 t=vec2(1./${Yt.shadow}.); vec2 u=(p.xy${e?"":"-uRange.zw*(p.z-uRange.x)"}-uLevel[${e}].xy)*uLevel[${e}].z+.5+uJitter.xy*t; float z=(uRange.x-p.z)*uRange.y; vec4 o=vec4(-.75,-.75,.75,.75)*t.xyxy;
#ifdef USE_REVERSED_DEPTH_BUFFER
  z=1.-z;
#endif

  return .25*(texture(uShadow[${e}],vec3(u+o.xy,z))+texture(uShadow[${e}],vec3(u+o.zy,z))+texture(uShadow[${e}],vec3(u+o.xw,z))+texture(uShadow[${e}],vec3(u+o.zw,z))); }`;var Dn={faint:1/8,detail:Yt.detail},Ku={value:0};D.common+=`
float shown(float n){ return smoothstep(1.,2.,n); }
#define FAINT ${Dn.faint.toFixed(4)}
#define DETAIL_PIXEL ${Dn.detail.toFixed(4)}
`;D.lights_pars_begin+=`
uniform sampler2DShadow uShadow[3]; uniform vec4 uLevel[3],uRange[1],uBox[2],uJitter[1],uView[2]; uniform sampler3D uField[1]; uniform ${C?"sampler2DArray":"sampler2D"} uFloor[1],uLamp[1]; float exposed(){ return uView[1].x; } float coneLight(){ return uView[1].y; } vec3 skyStep(){ return uBox[1].xyz; }
#define uRange uRange[0]
#define uBox uBox[0]
#define uJitter uJitter[0]
#define uView uView[0]
#define NIGHT uView.w
float litSun=1.,litOpen=1.,litHigh=9.; vec4 litField=vec4(.5,1.,.5,1.); // litHigh: metres above the ground, litField: the sky that is seen from there, as the field holds it (both known after the light of the sky has been worked out)
#define HAS_COVER
float litCover=1.;
#define LIT_GROUND ${oe(q.sunE.map((e,t)=>(e*q.sun[1]+q.skyUp[t])*.17/Math.PI))} // the light an open ground of .17 gives back by day: what stands before the lower half of a mirroring metal (materials/coating.js, which the server reads too and which therefore knows no sky)
/* A surface that is cut out of a picture (leaves) or fades in (a tree changing its level of detail) says how much of the pixel it covers. In a multisampled picture that share of the samples
   is written (alpha to coverage: the edges come out smooth and nothing depends on the frame before); without samples the pixel is kept or dropped against its own number q.
   SECOND: the surface was drawn once before, depth only (domains/terrain/ground/greens/_module/runtime/shading.js): which samples it covers is already in the depth buffer and this pass draws where the depth is equal. */
#ifdef SECOND
#define cover(a,q) { litCover*=(a); }
#elif defined( ALPHA_TO_COVERAGE )
#define cover(a,q) { litCover*=(a); if(litCover<=0.) discard; }
#else
#define cover(a,q) { if((a)<=(q)) discard; }
#endif
${mo}${po}${ua}${Ns}${C?kn:Us}${xn}
#define litWorld() (cameraPosition-(vec4(vViewPosition,0.)*viewMatrix).xyz)
#ifdef DIFFUSE_ONLY
float sunlight(vec3 P,vec3 n){ return 0.; }
#else
${[0,1,2].map(Gs).join(`
`)}

float sunlight(vec3 P,vec3 n){ // n: the real surface, not a bumped one
  const vec3 sx=${Je(M.r)},sy=${Je(M.u)},sz=${Je(M.d)}; float c=dot(n,sz),s=sqrt(max(1.-c*c,0.)); vec3 p=vec3(dot(P,sx),dot(P,sy),dot(P,sz)),q=vec3(dot(n,sx),dot(n,sy),c);
  /* Three maps of the sun's view lie inside each other, each coarser than the one within. A point is read from the map whose cells are the size of a pixel there, as a picture is read
     at the copy that fits the pixel (docs/renderer.md, law 3): between two maps by the logarithm of the sizes, so the shadow is about as soft as one pixel wherever a map that fine
     reaches. Then it does not matter which map a point happens to lie in: the fine map may move on or change its size and the picture stays (laws 2 and 4). Read from the finest
     map it lay in, a shadow was sharper than the screen could show far away, and everything changed when the map did (apps/viewer/test/perf/approach.mjs, 2026-12-22).
     wa, wb: towards the rim of a map the next one takes over, across the outer quarter of its half width: where the map that fits does not reach, the next best is used. */
  vec2 a=abs((p.xy-uLevel[0].xy)*uLevel[0].z),b=abs((p.xy-uLevel[1].xy)*uLevel[1].z); float wa=1.-smoothstep(.36,.49,max(a.x,a.y)),wb=1.-smoothstep(.36,.49,max(b.x,b.y)),v=0.;
  float fp=max(distance(P,cameraPosition)*uView.z,1e-5); wa*=1.-clamp(log(fp/uLevel[0].w)/log(uLevel[1].w/uLevel[0].w),0.,1.); wb*=1.-clamp(log(fp/uLevel[1].w)/log(uLevel[2].w/uLevel[1].w),0.,1.); // fp: the size of a pixel at P (0 in a pass without an eye: the finest map)
  if(wb<1.) v=sun2(p+q*uLevel[2].w*(.5+2.*s)+vec3(0.,0.,uLevel[2].w*.4),0.);${C?`
  { vec2 e=abs((p.xy-uLevel[2].xy)*uLevel[2].z); v=mix(1.,v,1.-smoothstep(.36,.49,max(e.x,e.y))); } // cells have no widest map that holds everything: beyond this one lies the sun`:""}
  if(wb>0.&&wa<1.) v=mix(v,sun1(p+q*uLevel[1].w*(.5+2.*s)+vec3(0.,0.,uLevel[1].w*.4),0.),wb);
  if(wa>0.) v=mix(v,sun0(p+q*uLevel[0].w*(.6+2.2*s)+vec3(0.,0.,uLevel[0].w*.5),0.),wa); return v; }
#endif
/* The light of the lamps at night, at a point h metres above the ground: read from the map of what they give the ground (lamps() below), a little way out from the surface.
   A wall gets less than the ground, an underside only what the ground throws back; above the lamps, which shine downwards, there is none. */
${bo}
vec3 skylight(vec3 P,vec3 n,vec3 sky){ // sky: what the open sky would give; returns that times the part of it in sight, plus light thrown back by ground and walls
  float h,inSun;
  #ifdef SKY_NARROW
    vec4 v=mix(skyOver(P,vec3(0.,1.,0.),h,inSun),vec4(.5,1.,.5,1.),.5); // the sky over the place itself, not that a step before the surface: two walls three metres apart see the same one. Half of it is an open one: how much of it the trees beside hide nobody knows so near
  #else
    vec4 v=skyOver(P,n,h,inSun);
  #endif
  litHigh=h;
  #ifdef SKY_TOLD
    v=vec4(.5,1.,.5,1.); // an open sky: how much of it is hidden there lies in its colours already, and it is taken off once (standard.js)
  #endif
  litField=v; float full=1.5708+1.5708*n.y;
  vec3 d=vec3((v.x*2.-1.)*.767,v.y*1.535,(v.z*2.-1.)*.767); float c0=v.a*1.772; float e=max(.886227*c0+1.023328*dot(d,n),0.),up=clamp((.886227*c0+1.023328*d.y)*.3183,0.,1.); litOpen=clamp((e+.06)/(full+.06),0.,1.);
  #ifdef DIFFUSE_ONLY
    // Keep recesses legible in diffuse light, without an extra texture read.
    litOpen*=.7+.3*litOpen;
  #endif
  float sunny=mix(inSun,.65,(.5-.5*n.y)*max(h,0.)/(max(h,0.)+14.)); // the higher a soffit, the farther the sunlit ground it looks at
  vec3 back=(${oe(Is)}*sunny+${oe(q.skyUp)}*up)*vec3(.22,.215,.19); vec3 all=max(sky,vec3(0.))*litOpen+back*(.5-.5*n.y+(1.-litOpen)*(.5+.5*n.y)*.6)*mix(1.,.02,NIGHT);
  #ifndef LEAF
    all*=mix(1.,1.+.5*(1.-abs(n.y)),NIGHT); // at night the glow of the town comes from the side: walls get more of it than the ground // by day the shade is as dark as the light makes it: opening it up, the deeper the more, took the depth out of every recess
  #endif
  if(NIGHT>0.) { all+=lampLight(P,n,h)*NIGHT; if(beamOn()) all+=headBeam(P,n)*NIGHT; }
  return all; }
`;var Pn=(e,t,o)=>{let a=e.indexOf(t),n=e.indexOf(o,a);if(a<0||n<0)throw new Error("three.js shader changed: "+t);return[e.slice(0,a),e.slice(n+o.length)]};{let[e,t]=Pn(D.lights_fragment_begin,"#if ( NUM_DIR_LIGHTS > 0 ) && defined( RE_Direct )",`#pragma unroll_loop_end
#endif`),[o,a]=Pn(t,"vec3 irradiance = getAmbientLightIrradiance( ambientLightColor );",`irradiance += getLightProbeIrradiance( lightProbe, geometryNormal );
	#endif`);D.lights_fragment_begin=`
#ifdef CUTOUT
 { float q=fract(52.9829189*fract(dot(gl_FragCoord.xy+uJitter.zw,vec2(.06711056,.00583715)))); if(diffuseColor.a<mix(.5,.08+.84*q,uView.y)) discard; }
#endif
`+e+`
  vec3 litP=litWorld();
  #if defined( USE_LIGHT_PROBES )
    bool litSky=lightProbe[ 0 ].r+lightProbe[ 0 ].g+lightProbe[ 0 ].b>0.; // black: an eye under the ground (below.js). All that hangs on sun and sky is then left out
  #else
    const bool litSky=true;
  #endif
  #if ( NUM_DIR_LIGHTS > 0 ) && defined( RE_Direct )
    if(litSky){ getDirectionalLightInfo( directionalLights[ 0 ], directLight );
    #ifdef LEAF
      litSun=sunlight(litP,vec3(0.)); directLight.color*=litSun; RE_Direct( directLight, geometryPosition, geometryNormal, geometryViewDir, geometryClearcoatNormal, material, reflectedLight );
      reflectedLight.directDiffuse+=directLight.color*BRDF_Lambert(diffuseColor.rgb*vec3(1.1,1.15,.55))*float(LEAF)*(saturate(-dot(geometryNormal,directLight.direction))+.15);
    #else
      litSun=dot(geometryNormal,directLight.direction)>0.?sunlight(litP,transformNormalByInverseViewMatrix(nonPerturbedNormal,viewMatrix)):0.;
      directLight.color*=litSun; RE_Direct( directLight, geometryPosition, geometryNormal, geometryViewDir, geometryClearcoatNormal, material, reflectedLight );
    #endif
    }
  #endif
`+o+`vec3 irradiance=vec3(0.);
  #if defined( USE_LIGHT_PROBES )
    if(litSky){ vec3 wn=transformNormalByInverseViewMatrix(geometryNormal,viewMatrix); irradiance=skylight(litP,wn,shGetIrradianceAt(wn,lightProbe)); }
  #endif`+a}D.lights_fragment_maps+=`
#if defined( RE_IndirectSpecular ) && defined( STANDARD )
  { vec3 r=transformNormalByInverseViewMatrix(reflect(-geometryViewDir,geometryNormal),viewMatrix); radiance+=skyAt(r,material.roughness*8.)*litOpen; iblIrradiance+=irradiance*.3183; }
#endif
`;var ri=`
#if ( defined( ALPHA_TO_COVERAGE ) || defined( SECOND ) ) && defined( HAS_COVER )
 gl_FragColor.a=litCover<1.?clamp(litCover+(fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715))))-.5)*.25,0.,1.):1.; /* four samples a pixel give five steps of cover: a little noise of one step spreads them, so that something fading does not go in jumps */
#elif defined( OPAQUE )
 gl_FragColor.a=uView.x;
#endif
`,Ht="( defined( STANDARD ) || defined( LAMBERT ) || defined( PHONG ) || defined( TOON ) )";D.fog_pars_vertex=`#if defined( USE_FOG ) && !${Ht}
 varying vec3 vAir;
#endif
`;D.fog_vertex=`#if defined( USE_FOG ) && !${Ht}
 vAir=mvPosition.xyz;
#endif
`;D.lights_pars_begin=`#define FINISH
`+D.lights_pars_begin;D.alphatest_fragment=D.alphatest_fragment.replace("smoothstep( alphaTest, alphaTest + fwidth( diffuseColor.a ), diffuseColor.a );","clamp( ( diffuseColor.a - alphaTest ) / max( fwidth( diffuseColor.a ), .0001 ) + .5, 0., 1. );")+`
#if defined( USE_ALPHATEST ) && defined( ALPHA_TO_COVERAGE ) && defined( HAS_COVER )
 litCover*=diffuseColor.a;
#endif
`;D.fog_pars_fragment=`#if defined( USE_FOG ) && !${Ht}
 varying vec3 vAir;
#elif defined( USE_FOG )
#define vAir (-vViewPosition)
#endif
`;var ni=`
#if ${Ht} && defined( FALLEN )
 ownLight=totalEmissiveRadiance*(1.-FALLEN);
#elif ${Ht}
 ownLight=totalEmissiveRadiance;
#elif defined( SHINES ) || defined( ADDS_LIGHT )
 ownLight=gl_FragColor.rgb;
#endif
`,ii=e=>`
#ifdef GLASS
 ${mr(e)}
#else
 gl_FragColor.rgb=finish(${e});
#endif
`;D.tonemapping_fragment=`
#if !defined( USE_FOG ) && defined( FINISH )
#ifdef ADDS_LIGHT
 gl_FragColor.rgb*=gl_FragColor.a;
#endif
${ni}${ii("gl_FragColor.rgb")} ${ri}
#endif
`;D.fog_fragment=`
#if defined( USE_FOG ) && defined( FINISH )
 { vec3 av=(vec4(vAir,0.)*viewMatrix).xyz; vec3 thick=airDepth(length(av),cameraPosition.y,cameraPosition.y+av.y);${ni} ownLight*=1.-thick; vec3 kept=mix(gl_FragColor.rgb,airOf(av)
#ifdef GLASS
 *gl_FragColor.a /* the haze before the pane lies on what is behind it already */
#endif
 ,thick)
#ifdef ADDS_LIGHT
 *gl_FragColor.a
#endif
 ;${ii("kept")} }
 ${ri}
#endif
`;for(let e of["basic","points","sprite","dashed","matcap"])Ie[e]&&(Ie[e].fragmentShader=`#define FINISH
${sa}#define uView uView[0]
#define NIGHT uView.w
${mo}${po}
`+Ie[e].fragmentShader,Ie[e].uniforms.uView={value:me});var Xu={sun:.02,sky:.055*ca[1]},ie=new nr(new Be,new Wt({uniforms:{uView:{value:me.subarray(0,4)},uTall:{value:800}},transparent:!0,depthWrite:!1,blending:Va,vertexShader:"attribute vec4 tone; varying vec4 vTone; uniform float uTall; uniform vec4 uView; void main(){ vec4 p=modelViewMatrix*vec4(position,1.); gl_Position=projectionMatrix*p; float d=max(-p.z,1.),px=1.6*tone.a*uTall*projectionMatrix[1][1]*.5/d,least=uTall*.0042; gl_PointSize=max(px,least)*step(.01,uView.w); vTone=vec4(tone.rgb*uView.w*mix(.9,min(1.,px*px/(least*least)*1.5+.35),step(px,least)),1.); }",fragmentShader:"varying vec4 vTone; void main(){ vec2 c=gl_PointCoord*2.-1.; float r2=dot(c,c); if(r2>1.) discard; gl_FragColor=vec4(vTone.rgb*(exp(-r2*9.)*.9+exp(-r2*2.2)*.18)*(1.-r2),1.); }"})),Ws=new g;ie.frustumCulled=!1;ie.name="lamp-glow";ie.visible=!1;ie.renderOrder=9;ie.onBeforeRender=(e,t,o)=>{ie.material.uniforms.uTall.value=e.getCurrentViewport(Ws).w};var si=new No(new Re(...q.sunE.map(e=>e/(q.sunE[0]||1))),q.sunE[0]);si.position.copy(ia).multiplyScalar(300);var Vs=new dr(new ht().fromArray(q.sh.flat()),1),z=null,On=0,qn=(e,t)=>{if(C)return On=Fn(e,t)??On;if(!z)return 0;let o=Math.max(0,Math.min(z.nx-1,Math.round((e-z.x0)/z.c))),a=Math.max(0,Math.min(z.nz-1,Math.round((t-z.z0)/z.c)));return z.h[a*z.nx+o]};function js(e){z=e=Sn(e),C||ei.set([e.x0-e.c/2,e.z0-e.c/2,1/(e.nx*e.c),1/(e.nz*e.c),e.c,1.3,e.c])}var _n=[],$n=[],Bn=[],In=[],Ks=new dt().onBeforeRender,Ha=NaN,K=null,Xs=new Set(["curb","steps","paint","road","parking","sidewalk","plaza","path","soil","pitch"]),Nn=new Set(["curb","steps"]);function Ys(e){e?.alphaToCoverage&&!Ma?(e.alphaToCoverage=!1,e.defines={...e.defines,CUTOUT:""},e.needsUpdate=!0):Ma&&e?.defines&&("LEAF"in e.defines||"COVER"in e.defines)&&!("SECOND"in e.defines)&&!e.alphaToCoverage&&(e.alphaToCoverage=!0,e.needsUpdate=!0)}var za=new xo,Un=new or;function Yu(e){let t=0,o=0,a=new Io,n=new Io;e.updateMatrixWorld();let s=(r,l)=>{if(!(!r.visible&&!r.userData.clustered)){if(r.isMesh){let i=r.material;if(Ys(i),l&&(i?.transparent&&(r.layers.enable(Hn),In.push(r)),hn&&r.userData.share&&!r.userData.ask&&(r.userData.ask=r.onBeforeRender,r.onBeforeRender=Ks),r.userData.ask&&$n.push(r)),Xs.has(r.name)&&Bn.push(r),(Nn.has(r.name)||r.userData.b)&&(r.castShadow=!0),r.castShadow&&(r.layers.enable(St),!l&&!Nn.has(r.name)&&r.layers.enable(go),!r.userData.forOthers)){let c=r.geometry,u=r.matrixWorld.elements;t=(t*31+r.id*7+c.id*13+(r.instanceMatrix?.count??r.count??0)+u[12]*3.1+u[13]*5.3+u[14]*7.7+u[0]*11)%1e9,o++;let f=r.isInstancedMesh?(r.boundingBox||r.computeBoundingBox(),r.boundingBox):(c.boundingBox||c.computeBoundingBox(),c.boundingBox);f&&!f.isEmpty()&&(n.copy(f).applyMatrix4(r.matrixWorld),[n.min.x,n.min.y,n.min.z,n.max.x,n.max.y,n.max.z].every(Number.isFinite)?a.union(n):r.userData.bad||(r.userData.bad=!0,console.warn("그림자 범위에서 뺌 (NaN 좌표):",r.name||r.type)))}}for(let i of r.children)s(i,l)}};{let r=[];for(let i of e.children){i.userData.lamps&&r.push(i.userData.lamps);for(let c of i.children)c.userData.lamps&&r.push(c.userData.lamps)}let l=r.map(i=>i.length+":"+(i[0]?.[0]??0)+":"+(i.at(-1)?.[2]??0)).join();l!==Kn&&(Kn=l,Le=r.flat(),di())}$n=[],Bn=[],In=[],_n=e.children.filter(r=>r.getObjectByName("pond"));for(let r of[si,Vs])r.layers.enable(Hn);for(let r of e.children)s(r,_n.includes(r));return o+t===Ha?!1:(Ha=o+t,K=o&&!a.isEmpty()?a:null,!0)}var li=e=>{let t=[1e9,1e9,1e9],o=[-1e9,-1e9,-1e9];for(let a=0;a<8;a++){let n=new ne(a&1?K.max.x:K.min.x,a&2?K.max.y:K.min.y,a&4?K.max.z:K.min.z);[e.r,e.u,e.d].forEach((s,r)=>{let l=n.dot(s);t[r]=Math.min(t[r],l),o[r]=Math.max(o[r],l)})}return{cx:(t[0]+o[0])/2,cy:(t[1]+o[1])/2,R:Math.max(o[0]-t[0],o[1]-t[1])/2+4,z0:t[2]-30,z1:o[2]+5}},_=[null,null,null],ae=new ne,Ye=new ne,Gn=null,Ta=1;function ci(e){e.getWorldDirection(Ye);let t=Math.max(1.5,e.position.y-qn(e.position.x,e.position.z)),o=Math.hypot(Ye.x,Ye.z)||.001,a=Math.min(Math.PI-.1,Math.max(.06,Math.asin(-Ye.y)+e.fov*Math.PI/360)),n=t/Math.sin(a),s=Math.log2(n*1.6/26);Math.abs(s-Ta)>.62&&(Ta=Math.max(0,Math.round(s)));let r=Math.min(416,26*2**Ta),l=Math.min(t/Math.tan(a),900)+r*.75;return ae.set(e.position.x+Ye.x/o*l,0,e.position.z+Ye.z/o*l),ae.y=qn(ae.x,ae.z),r}var re={maps:[0,0,0],sky:0,now:-1,cache:!0,reused:0,late:!1};function Lo(e,t,o,a,n,s,r,l){Ae[o].width!==Ft&&Ae[o].setSize(Ft,Ft);let i=2*s/Ft;re.maps[o]++,re.now=o,o||($[2]=l?.[0]||0,$[3]=l?.[1]||0),a=Math.round(a/i)*i,n=Math.round(n/i)*i,C&&xa(o,M,a,n,s,i,i<.08),Ca(e,t,Ae[o],M,a,n,s,r.z0,r.z1,i<.08,l,!o&&i<.08),Da.set([a,n,.5/s,i],o*4),_[o]={..._[o],cx:a,cy:n,R:s,n:I.n},re.now=-1}var Ro=8,ui=(e,t)=>[Math.round(e/Ro)*Ro,Math.round(t/Ro)*Ro];function Zu(e,t,o,a,n=!1,s=!0){if(re.late=!1,T)return 0;if(C)return Qs(e,t,o,a,n,s);a&&za.reset();let r=0;if(a&&(_.fill(null),Gn=null),!s)return 0;if(!K)return $.set([0,0,0,0]),0;let l=Gn||=li(M),i=ci(o),c=ae.dot(M.r),u=ae.dot(M.u),[f,m]=ui(o.position.x,o.position.z),d=0;$[0]=l.z1,$[1]=1/(l.z1-l.z0),_[2]||(Lo(e,t,2,l.cx,l.cy,l.R,l),d++);for(let[h,p]of[[0,i],[1,Math.min(i*5,700)]]){let v=p/4,y=Math.round(c/v)*v,E=Math.round(u/v)*v,b=_[h],k=!1;if(b&&b.R===p){if(b.gx===y&&b.gy===E&&(h||b.ex===f&&b.ez===m))continue;if(d||n){re.late=!0;continue}b.gx===y&&b.gy===E&&(k=!$[2]&&!$[3])}if(!h)if(re.cache&&!vr(p)){let x=2*p/Ft<.08?St:go;if(za.unchanged(t,x,k?Un:null)&&k){b.ex=f,b.ez=m,re.reused++,r++,d++;continue}}else za.reset();Lo(e,t,h,y,E,p,l),h||Un.copy(xe.shadow.getFrustum()),Object.assign(_[h],{gx:y,gy:E,ex:f,ez:m}),d++}return d-r}var La=[{},{},{}],Aa=[0,0,0],Lt=[],At={z0:0,z1:0},Zs=!1;function Qs(e,t,o,a,n,s){if(a&&Tt(),Zs=s,!s)return 0;let{DEEP:r}=ga,l=ci(o),i=ae.dot(M.r),c=ae.dot(M.u),u=Math.round(ae.dot(M.d)/r)*r,[f,m]=ui(o.position.x,o.position.z);pa(l,Aa);for(let d=0;d<3;d++){let h=Aa[d]/4;Object.assign(La[d],{x:Math.round(i/h)*h,y:Math.round(c/h)*h,R:Aa[d],z:u,ex:d?0:f,ez:d?0:m})}va(_,La,Ke,I.picture,n,Lt),re.late=Lt.late,At.z0=u-1.5*r,At.z1=u+1.5*r,$[0]=At.z1,$[1]=1/(3*r),!Lt.includes(0)&&I.dt>0&&_[0].n!==I.n&&wn(t)&&Lo(e,t,0,_[0].x,_[0].y,_[0].R,At);for(let d of Lt){let h=La[d];Lo(e,t,d,h.x,h.y,h.R,At),Object.assign(_[d],h)}return Lt.length}var Ao=new Se(new Be().setAttribute("position",new U(new Float32Array([-1,-1,0,3,-1,0,-1,3,0]),3))),fi=new $e,Fo=Object.assign(new ur,{updateProjectionMatrix(){}});Ao.frustumCulled=!1;fi.add(Ao);function ve(e,t,o,a,n=null){Ao.material=t,e.setRenderTarget(o,a);let s=()=>e.render(fi,Fo);n?n(s):s(),e.setRenderTarget(null)}var Wn=new Set,Z=(e,t,o)=>{let a=new sr({glslVersion:Qa,depthTest:!1,depthWrite:!1,uniforms:Object.fromEntries(Object.entries(e).map(([n,s])=>[n,{value:s}])),vertexShader:"in vec3 position; out vec2 v; void main(){ v=position.xy*.5+.5; gl_Position=vec4(position.xy,0.,1.); }",fragmentShader:`precision highp float; precision highp sampler2DShadow; precision highp sampler3D; in vec2 v; out vec4 o;
${t}`,...o});return Wn.add(a),a.addEventListener("dispose",()=>Wn.delete(a)),a},Js=e=>{let t=(.5+e*.7548776662)%1,o=(.5+e*.569840291)%1,a=.06+.93*t,n=Math.sqrt(1-a*a),s=2*Math.PI*o;return new ne(n*Math.cos(s),a,n*Math.sin(s))},Fe=null,se=null,Me=null,So=null,X=0,ot,et,ke,el=null,Oa=[],Fa=3072,Ze=Mt(1);var Le=null,Vn=null,jn="",Kn="",tl=e=>{let t=0;for(let o=0;o<e.length;o+=97)t+=e[o];return e.length+":"+t};function di(){if(C||!z||!Le)return;let e=tl(z.h);if(Vn===Le&&jn===e)return;Vn=Le,jn=e;let{nx:t,nz:o,px:a}=zn(z,Le),n=new A(a,t,o);Object.assign(n,{minFilter:L,magFilter:L,needsUpdate:!0}),zo[0]!==Pa&&zo[0].dispose(),zo[0]=n;let s=Le.length,r=new Float32Array(s*3),l=new Float32Array(s*4);Le.forEach(([i,c,u,f,m,d,h],p)=>{r.set([i,c-.06,u],p*3),l.set([f,m,d,Math.sqrt(h)],p*4)}),ie.visible=s>0,ie.geometry.dispose(),ie.geometry=new Be().setAttribute("position",new U(r,3)).setAttribute("tone",new U(l,4))}function ol(){let{nx:e,nz:t}=z;Fe?.dispose(),So?.dispose();for(let o of[se,Me])o&&(o.texture===Ct[0]||o.texture===kt[0]?Oa.push(o):o.dispose());So=new A(z.h,e,t,Oo,B),So.needsUpdate=!0,Fe=Sa(0,e*4,t*4,0,{type:be,minFilter:qe,magFilter:qe,depthBuffer:!1}),se=Sa(0,e,t,Y,Cn),Me=Sa(0,e,t,0,{...Cn,format:ft,type:be}),al();for(let o of[ot,et,ke]){let a=o.uniforms;a.uH&&(a.uH.value=So),a.uG?.value.set(z.x0,z.z0,z.c,0),a.uSum&&(a.uSum.value=Fe.texture),a.uCells&&(a.uCells.value=[e,t])}}function al(){if(ot)return;let e=`uniform sampler2D uH; uniform vec4 uG; uniform ivec2 uCells; float heightOf(int l){ return 1.5*(exp2(float(l)/${Yn(Xn)})-1.); }`,t=[1,1];if(ot=Z({uH:null,uG:new g,uCells:t,uMap:Ze.depthTexture,uR:new ne,uU:new ne,uD:new ne,uC:new g,uZ:new O},`${e} uniform sampler2DShadow uMap; uniform vec3 uR,uU,uD; uniform vec4 uC; uniform vec2 uZ;
    void main(){ ivec2 n=uCells,p=ivec2(gl_FragCoord.xy),q=p/n,c=p-q*n; float h=max(heightOf(q.y*4+q.x),.35); vec3 P=vec3(uG.x+float(c.x)*uG.z,texelFetch(uH,c,0).r+h,uG.y+float(c.y)*uG.z); P+=uD*.35; vec2 u=(vec2(dot(P,uR),dot(P,uU))-uC.xy)*uC.z+.5; float zz=(uZ.x-dot(P,uD))*uZ.y;
#ifdef REV
      zz=1.-zz;
#endif
      float a=texture(uMap,vec3(u,zz));
      o=vec4(.4886*uD,.2821)*a; }`,{defines:ka?{REV:""}:{},blending:Oe,blendSrc:Ee,blendDst:Ee,blendSrcAlpha:Ee,blendDstAlpha:Ee,transparent:!0}),et=Z({uSum:null,uCells:t,uN:1,uL:0},`uniform sampler2D uSum; uniform float uN; uniform int uL; uniform ivec2 uCells;
    vec4 at(ivec2 c){ c=clamp(c,ivec2(0),uCells-1); return texelFetch(uSum,c+ivec2(uL%4,uL/4)*uCells,0)*uN; } // cells inside a building see nothing and would darken its walls: they take the value of their neighbours outside
    void main(){ ivec2 c=ivec2(gl_FragCoord.xy); vec4 s=at(c); if(s.a<.05){ vec4 t=vec4(0.); float w=0.; for(int j=-2;j<=2;j++) for(int i=-2;i<=2;i++){ vec4 q=at(c+ivec2(i,j)); float k=q.a<.05?0.:1./float(i*i+j*j); t+=q*k; w+=k; } if(w>0.) s=t/w; }
      o=vec4(s.x/.767*.5+.5,s.y/1.535,s.z/.767*.5+.5,s.a/1.772); }`),T){ke=Z({uH:null},`uniform sampler2D uH;
      void main(){ o=vec4(texelFetch(uH,ivec2(gl_FragCoord.xy),0).r-60.,0.,0.,1.); }`);return}ke=Z({uH:null,uG:new g,uCells:t,uSun:ai[2],uSum:null,uL:new g,uZ:new O,uKnown:0},`${e} uniform sampler2DShadow uSun; uniform sampler2D uSum; uniform vec4 uL; uniform vec2 uZ; uniform float uKnown;
    const vec3 sx=${Je(M.r)},sy=${Je(M.u)},sz=${Je(M.d)};
    void main(){ ivec2 n=uCells,c=ivec2(gl_FragCoord.xy); float h=texelFetch(uH,c,0).r,t=0.,w=0.; for(int i=0;i<28;i++){ float a=float(i)*2.39996,r=sqrt((float(i)+.5)/28.)*9.; vec2 d=r*vec2(cos(a),sin(a)); ivec2 q=clamp(c+ivec2(round(d/uG.z)),ivec2(0),n-1); float k=uKnown>0.&&texelFetch(uSum,q,0).a*uKnown<.05?.02:1.;
        vec3 P=vec3(uG.x+float(c.x)*uG.z+d.x,texelFetch(uH,q,0).r+.4,uG.y+float(c.y)*uG.z+d.y); float zz=(uZ.x-dot(P,sz))*uZ.y;
#ifdef REV
        zz=1.-zz;
#endif
        t+=k*texture(uSun,vec3((vec2(dot(P,sx),dot(P,sy))-uL.xy)*uL.z+.5,zz)); w+=k; } o=vec4(h-60.,t/w,0.,1.); }`,{defines:ka?{REV:""}:{}})}function rl(e){let t=Jn(e)?_o:Ut;for(let o of[Ae[0],Ae[1],Ae[2],Ze])o&&(o.depthTexture.compareFunction=t,e.initRenderTarget(o))}var nl=e=>{let t=new $e;for(let o of[ot,et,ke]){let a=new Se(Ao.geometry,o);a.frustumCulled=!1,t.add(a)}return e.compileAsync(t,Fo).catch(o=>console.warn("하늘빛 셰이더를 미리 만들지 못함",o))},tt=null;async function Qu(e,t){if(!T||C)return t();if(tt=await yr("sky-light",async()=>(await t(),null),{pack:()=>il(e),unpack:o=>o}),!!tt)try{await t()}finally{tt=null}}function il(e){if(!K||!se||Ct[0]!==se.texture||X<Qe)return null;let{nx:t,nz:o}=z,a=t*o*4,n=new Uint8Array(12+a*Y),s=e.getContext();new Uint32Array(n.buffer,0,3).set([t,o,Y]);for(let r=0;r<Y;r++)e.setRenderTarget(se,r),s.readPixels(0,0,t,o,s.RGBA,s.UNSIGNED_BYTE,n.subarray(12+a*r,12+a*(r+1)));return e.setRenderTarget(null),n}function sl(e){let{nx:t,nz:o}=z,[a,n,s]=new Uint32Array(tt,0,3);if(a!==t||n!==o||s!==Y)return console.error(`/cars/_/baked/sky-light ${a} x ${n} x ${s}: the ground here has ${t} x ${o} x ${Y}`),!1;let r=new ee(new Uint8Array(tt,12),t,o,Y);Object.assign(r,{minFilter:L,magFilter:L,needsUpdate:!0}),e.initTexture(r),r.source.data={width:t,height:o,depth:Y},se.dispose(),se={texture:r,dispose:()=>r.dispose()},ve(e,ke,Me),Ct[0]=r,kt[0]=Me.texture;for(let l of Oa.splice(0))l.dispose();return X=Qe,!0}async function Ju(e){rl(e),!C&&(z||js({x0:-512,z0:-512,nx:32,nz:32,c:32,h:new Float32Array(1024)}),ol(),di(),X=0,!(tt&&sl(e))&&(e.setRenderTarget(Fe),e.setClearColor(0,0),e.clear(),e.setRenderTarget(null),await(el??=nl(e))))}var ef=()=>!!(K&&Fe&&X<Qe);function tf(e,t,o=2){for(Ze.width!==Fa&&Ze.setSize(Fa,Fa);o--&&X<Qe;X++){re.sky++;let n=Qn(Js(X)),s=li(n);Ca(e,t,Ze,n,s.cx,s.cy,s.R,s.z0,s.z1,!1);let r=ot.uniforms;r.uR.value.copy(n.r),r.uU.value.copy(n.u),r.uD.value.copy(n.d),r.uC.value.set(s.cx,s.cy,.5/s.R,0),r.uZ.value.set(s.z1,1/(s.z1-s.z0)),ve(e,ot,Fe)}if(![8,24,Qe].includes(X))return!1;let a=2*Math.PI/X;et.uniforms.uN.value=a;for(let n=0;n<Y;n++)et.uniforms.uL.value=n,ve(e,et,se,n);if(!T){let n=ke.uniforms;n.uL.value.fromArray(Da,8),n.uZ.value.set($[0],$[1]),n.uKnown.value=a}(!T||kt[0]!==Me.texture)&&ve(e,ke,Me),Ct[0]=se.texture,kt[0]=Me.texture;for(let n of Oa.splice(0))n.dispose();return X===Qe&&(Ze.setSize(1,1),Fe.dispose()),!0}var of=()=>{Ha=NaN};var Pt=[32,20],nt=-20,qt=32,Co={on:!0,exact:!1,day:T?0:.4,dim:-4.5,bright:0,share:.85,bend:.75,most:9,least:-3,toLight:1,toDark:1.5},hi=(e,t)=>e<=-t?0:e>=t?e:(e+t)**2/(4*t),ll=(e,t=Co)=>t.on?Math.min(t.most,Math.max(t.least,t.day+t.share*(hi(t.dim-t.day/t.share-e,t.bend)-hi(e-t.bright,t.bend)))):0,cl=(e,t,o,a=Co)=>t+(e-t)*Math.exp(-o/(t<e?a.toLight:a.toDark));var Ba=12,Mo=2**Ba-1,Ia=.01,ul=.1,at=0,ge=0,mi=0,we=!0,xi=null,qa=null,Dt=null,ko=null,rt=!1,Ho=!1,pi=-1e9,gi=new URLSearchParams(globalThis.location?.search||"").has("tool"),wi=`vec4 pack(float x){ float q=clamp((x-(${nt}.))/${qt}.,0.,1.)*65535.,hi=floor(q/256.); return vec4(hi/255.,floor(q-hi*256.)/255.,0.,1.); }`,yi=`float open(vec4 c){ return float(${nt})+${qt}.*(floor(c.r*255.+.5)*256.+floor(c.g*255.+.5))/65535.; }`,_a=Z({uShot:null,uE:1},`uniform sampler2D uShot; uniform float uE; ${bt}${wi}
  void main(){ float s=0.; vec2 cell=1./vec2(${Pt.map(e=>e+".").join(",")}); for(int j=0;j<6;j++) for(int i=0;i<6;i++){ vec3 c=texture(uShot,v+(vec2(i,j)-2.5)/6.*cell).rgb; s+=log2(max(dot(lightOf(decode(c)),vec3(.2126,.7152,.0722))/uE,exp2(${nt}.))); } o=pack(s/36.); }`),vi=Z({uGrid:null},`uniform sampler2D uGrid; ${wi}${yi} void main(){ float s=0.,n=0.; for(int j=0;j<${Pt[1]};j++) for(int i=0;i<${Pt[0]};i++){ vec2 p=(vec2(i,j)+.5)/vec2(${Pt.map(e=>e+".").join(",")})*2.-1.; float k=exp(-1.5*dot(p,p)); s+=k*open(texelFetch(uGrid,ivec2(i,j),0)); n+=k; } o=pack(s/n); }`),$a=Z({uOne:null,uBit:0},`uniform sampler2D uOne; uniform int uBit; ${yi} void main(){ int q=int((open(texelFetch(uOne,ivec2(0),0))-(${nt}.))/${qt}.*${Mo}.+.5); if(((q>>uBit)&1)==0) discard; o=vec4(1.); }`),fl=new Set,Ei=e=>{xi=e,ge=Math.min(ll(e),...[...fl].map(t=>t.most))},Ot=e=>{at=e},bi=()=>2**at,lf=(e=null)=>{we=!0,Ho=rt,e!==null&&Co.on&&Ot(e)};function dl(e,t,o=!1){if(!o&&(rt||!we&&!I.past(pi,ul)))return;pi=I.picture;let a=e.getContext(),n=(s,r)=>new _e(s,r,{depthBuffer:!1,minFilter:qe,magFilter:qe});if(qa||=n(...Pt),Dt||=[n(1,1),n(1,1)],ko||=Array.from({length:Ba},()=>a.createQuery()),_a.uniforms.uShot.value=t,_a.uniforms.uE.value=me[4],ve(e,_a,qa),vi.uniforms.uGrid.value=qa.texture,ve(e,vi,Dt[0]),$a.uniforms.uOne.value=Dt[0].texture,o||Co.exact){let s=new Uint8Array(4);e.readRenderTargetPixels(Dt[0],0,0,1,1,s),Ei(nt+qt*Math.round((s[0]*256+s[1])/65535*Mo)/Mo),!o&&(we||gi)&&(we=!1,Ot(ge));return}ve(e,$a,Dt[1],void 0,s=>{for(let r=0;r<Ba;r++)$a.uniforms.uBit.value=r,a.beginQuery(a.ANY_SAMPLES_PASSED,ko[r]),s(),a.endQuery(a.ANY_SAMPLES_PASSED)}),rt=!0}function cf(e,t=I.picture*1e3){let o=e.getContext(),a=Math.min(.1,(t-mi)/1e3);if(mi=t,rt&&o.getQueryParameter(ko.at(-1),o.QUERY_RESULT_AVAILABLE)){if(rt=!1,Ho)return Ho=!1,!0;if(Ei(nt+qt*ko.reduce((n,s,r)=>n+(o.getQueryParameter(s,o.QUERY_RESULT)?2**r:0),0)/Mo),(we||gi)&&(we=!1,Math.abs(ge-at)>Ia))return Ot(ge),!0}return we||xi===null||Math.abs(ge-at)<=Ia?!1:(Ot(cl(at,ge,a)),!0)}function uf(e,t){dl(e,t,!0),we=!1,Ho=rt;let o=Math.abs(ge-at)>Ia;return o&&Ot(ge),o}var hl=.0142,ml=34,pl=14e3,Ce=.225,vl=2.6,Do=1.44/2**3.5,xl=pl/ml**2,He=7,it=.75,st=12.8,gl=e=>{let t=Math.max(0,1-(e/He)**2);return st/(1+st*e**(1/Ce))*t*t},wl=Array.from({length:400},(e,t)=>(t+.5)/400*He).reduce((e,t)=>e+gl(t)*2*Math.PI*t*He/400,0).toFixed(2),Na={veil:.085,streak:3e-4,needles:.065},Ti=Math.PI/180,yl=12,Ri=.012,El=2.5;var le=8,_t=new Set,Ua=new A(new Float32Array(4*le),le,1,P,B);Ua.needsUpdate=!0;var Li=new U(new Float32Array([-1,-1,0,1,-1,0,1,1,0,-1,1,0]),3),Ai=new U(new Uint16Array([0,1,2,0,2,3]),1),bl=(e,t)=>`uniform sampler2D uDots; uniform vec4 uRun,uCd,uRed; /* uRun: s, m the drawn decks lie over the lanes, x and z of what the live traffic is made round; uCd: beside the beam, in the beam, tail, brake; uRed: the red, and how steeply the beam ends upwards */
  vec4 dotAt(float i){ int n=int(i); return texelFetch(uDots,ivec2(n&${lt-1},n>>${Math.log2(lt)}),0); }
  bool flows(out vec4 at,out vec4 way,out vec4 tone){ float p=sin(aAt.z*${e.toFixed(7)}+uRun.x*${t.toFixed(7)}),s=mod(aAt.z+aWay.x*uRun.x+aWay.y*p,aAt.y),h=dotAt(aAt.x).w,i=floor(s/h); vec3 a=dotAt(aAt.x+i).xyz,b=dotAt(aAt.x+i+1.).xyz; at=vec4(mix(a,b,s/h-i)+vec3(0.,uRun.y+.7,0.),0.);
    vec3 to=uEye-at.xyz; float d=length(to),c=dot(to,normalize(b-a))/d,there=smoothstep(aWay.w-60.,aWay.w-10.,distance(at.xz,uRun.zw))*min(1.,min(s,aAt.y-s)/30.); if(there<=0.) return false;
    bool comes=c>0.; float cd=comes?(uCd.x+uCd.y*pow(c,12.)/(1.+pow(max(0.,to.y/d)/uRed.w,2.)))*min(1.,4.*c):(uCd.z+uCd.w*smoothstep(-.15,.15,p+aWay.z))*min(1.,-2.*c); way=vec4(to/d,0.); tone=vec4(comes?aTone.rgb:uRed.rgb,cd*there*aTone.w); return true; }`,lt=1024,xf=2**(.5/Ce),Si=1/Ce-1,Rl=e=>`sqrt(1.8+2.13*${e}*${e})`,zi=1.35;var Sl=(e,t="")=>`precision highp float; precision highp sampler2D; in vec3 position; in vec4 aAt,aWay,aTone; ${t?"const vec2 aFace=vec2(0.);":"in vec4 aLong; in vec2 aFace; uniform sampler2D uBends;"} ${e}
  uniform mat4 uSees,uMove; uniform vec3 uEye; uniform vec2 uBlur,uKm; uniform float uOpen,uUnit,uFocus; uniform vec3 uLook;
  out vec2 v,vAt; flat out vec2 vGo; flat out vec4 vTone; flat out vec4 vSize; flat out vec4 vGlow; flat out vec3 vFlaw; flat out vec3 vLine; flat out vec4 vSee; flat out vec3 vFace; flat out vec4 vBend0,vBend1,vBend2,vBend3;
  float dice(vec2 p){ return fract(sin(dot(p,vec2(127.1,311.7)))*43758.5453); } float slow(vec2 p){ vec2 i=floor(p),f=p-i; f*=f*(3.-2.*f); return mix(mix(dice(i),dice(i+vec2(1.,0.)),f.x),mix(dice(i+vec2(0.,1.)),dice(i+vec2(1.)),f.x),f.y); }
  ${t}
  void main(){ v=vec2(0.); vLine=vec3(0.); vSee=vec4(1.); vFace=vec3(1.,0.,1.); vBend0=vBend1=vBend2=vBend3=vec4(0.); gl_Position=vec4(2.,2.,2.,1.); vec4 At=aAt,Way=aWay,Tone=vec4(aTone.rgb,max(aTone.w,1e-4)); ${t&&"if(!flows(At,Way,Tone)) return;"} vec4 p=uSees*vec4(At.xyz,1.); float z=-p.z; if(z<uLens.z||At.w<uKm.x||At.w>uKm.y) return; ${t&&"if(abs(p.x)>.55*uLens.x*z||abs(p.y)>.55*uLens.y*z) return; /* so far off it is a small thing: beside the picture it is out of it */"}
    vec2 at=(p.xy/z/uLens.xy+.5)*uPx.xy; float lie=0.; ${t?"":`vec3 Q[${le}]; vec2 S[${le}],runs=vec2(1.,0.),half2=vec2(0.); int m=0; bool ring=false; /* its points, before the eye and on the picture; the way it runs, and half of what it takes up along that and across */
    if(aLong.w>0.){ int row=int(aLong.w)-1; vec4 a=texelFetch(uBends,ivec2(0,row),0); m=int(a.w); for(int i=0;i<m;i++) Q[i]=(uSees*vec4(texelFetch(uBends,ivec2(i,row),0).xyz,1.)).xyz; ring=a.xyz==texelFetch(uBends,ivec2(m-1,row),0).xyz; } else if(dot(aLong.xyz,aLong.xyz)>0.){ vec3 h=mat3(uSees)*aLong.xyz; m=2; Q[0]=p.xyz-h; Q[1]=p.xyz+h; }
    if(m>0){ for(int i=0;i<m;i++){ Q[i].z=min(Q[i].z,-uLens.z); S[i]=(Q[i].xy/-Q[i].z/uLens.xy+.5)*uPx.xy; if(i>0) lie+=distance(S[i],S[i-1]); } for(int i=m;i<${le};i++) S[i]=S[m-1];
      if(lie>.25){ vec2 c=S[m-1]-S[0],lo=vec2(1e9),hi=vec2(-1e9); float n=length(c); if(n>.01) runs=c/n; for(int i=0;i<m;i++){ vec2 o=vec2(dot(S[i],runs),dot(S[i],vec2(-runs.y,runs.x))); lo=min(lo,o); hi=max(hi,o); } half2=.5*(hi-lo); vec2 o=.5*(lo+hi); at=runs*o.x+vec2(-runs.y,runs.x)*o.y; vBend0=vec4(S[0]-at,S[1]-at); vBend1=vec4(S[2]-at,S[3]-at); vBend2=vec4(S[4]-at,S[5]-at); vBend3=vec4(S[6]-at,S[7]-at); } else lie=0.; }`}
    vec3 to=uEye-At.xyz; float d=length(to),c=dot(to/d,Way.xyz); bool wall=Way.w>0.; vec3 along=wall?normalize(vec3(Way.z,1e-6,-Way.x)):vec3(0.); float ca=dot(to/d,along),sine=sqrt(max(0.,1.-ca*ca)),share=wall?(${.25}+${.75}*max(0.,c))*(${.1.toFixed(4)}+${vt.toFixed(4)}*sine):smoothstep(.05,.6,c); /* from the side a lens shows nothing */ if(share<=0.) return; if(!wall) share*=exp(-d*${(3.912/na).toExponential(4)}); /* the air on the way */
    float open=uOpen*uUnit/${Do.toFixed(6)},core=.5*${hl}*pow(Tone.w*share/(d*d)*open/${xl.toFixed(4)},${Ce})*uFocus,parts=1.,all=core; if(lie>0.) for(int i=0;i<3;i++){ parts=1.+lie/(${zi}*max(core,${it})); core=all*pow(parts,-${Ce}); } float k=min(1.,core*core/${(it*it).toFixed(4)}),wide=wall?.5*${vl.toFixed(1)}/z*uFocus:0.; core=max(core,${it}); float lit=Tone.w*share/(d*d)*uOpen*uUnit; k*=min(1.,lit/parts*uFocus*uFocus/(${wl}*core*core*k)); /* no more than came in */
    float own=wall?0.:.5*max(0.,-Way.w)/z*uFocus,far1=max(1.,.7*own); { float a=core*core/(core*core+own*own); k*=lie>0.?a:a*a; core/=sqrt(a); own=sqrt(a); } /* a lamp larger than its disc; own from here on: how much of a point it is */
    lit/=1.+lit/${El.toFixed(1)}; float deg=uFocus*${Ti.toFixed(6)},most=uLook.x*5.*lit,R=wall?0.:deg*min(${yl.toFixed(1)},sqrt(most/${Ri})); /* px: how far the veil goes */
    { float f=.5*aFace.x/z*uFocus,r2=f*f+${(it*it).toFixed(4)}; vFace=vec3(sqrt(r2),aFace.y*share*uOpen*(lie>0.?f/sqrt(r2):f*f/r2),1.+1.5*f*f/r2); } /* its face: as large as it is, never less than a dot, and what it has of light spread over that (a strip loses in its height alone); the rim is that of a dot, or sharp */
    float kw=min(1.,wide*wide/4.)*open; if(k<.004&&kw<.004&&R<1.&&vFace.y<.004) return;
    // seen: five places along the fitting, spread by a pixel, or over the face of a lamp near by, that somebody walks past. A wall that runs along with the look is one pixel further in nearer by as much as that pixel covers of it
    float slack=wall?.4+z*min(.5,1.5/(uFocus*max(sine,1e-3))):.4+z*.004,seen=0.; vec3 l=mat3(uSees)*along*Way.w;
    ${t?"":`if(lie>0.){ seen=1.; vec4 four; for(int i=0;i<4;i++){ float f=(.05+.3*float(i))*lie,run=0.; vec3 q=Q[0]; vec2 way=runs; for(int j=1;j<m;j++){ float l=distance(S[j],S[j-1]); if(f>=run&&l>0.){ q=mix(Q[j-1],Q[j],min(1.,(f-run)/l)); way=(S[j]-S[j-1])/l; } run+=l; } vec2 side=far1*vec2(-way.y,way.x),u=(q.xy/-q.z/uLens.xy+.5)*uPx.xy; float s=0.; for(int j=-1;j<2;j+=2) if(far(texelFetch(uDepth,clamp(ivec2(u+side*float(j)),ivec2(0),ivec2(uPx.xy)-1),0).r)>-q.z-slack) s+=.5; four[i]=s; } if(four==vec4(0.)) return; vSee=four; /* written once: an output picked by a counter is treated differently by some drivers */ } /* four places along it: what stands before a part of it hides that part */
    else`} for(int i=0;i<5;i++){ vec3 q=p.xyz+l*float(i-2)*.45; vec2 u=(q.xy/max(-q.z,uLens.z)/uLens.xy+.5)*uPx.xy+far1*(i==0?vec2(1.,0.):i==1?vec2(0.,1.):i==3?vec2(0.,-1.):i==4?vec2(-1.,0.):vec2(0.)); if(far(texelFetch(uDepth,clamp(ivec2(u),ivec2(0),ivec2(uPx.xy)-1),0).r)>-q.z-slack) seen+=.2; }
    if(seen<=0.) return;
    vec2 go=vec2(0.); if(wall&&uBlur.x>0.){ vec4 was=uMove*vec4(p.xyz,1.); if(was.w>0.){ go=(at-(was.xy/was.w*.5+.5)*uPx.xy)*uBlur.x; float n=length(go); go*=min(1.,uBlur.y/max(n,1e-3)); } } ${t?"":`if(lie>0.){ go=vec2(lie,ring?-float(m):float(m)); all=max(all,core); R=max(R,all*${He.toFixed(1)}); vLine=vec3(parts*core/lie,parts/(1.+lie/(${zi}*core)),smoothstep(.5,2.,lie/core)); }`} // drawn out like all that goes by (post.js); a lamp on another train goes its own way and stays round
    R=max(R,max(core*${He.toFixed(1)},wide)); if(vFace.y>0.) R=max(R,2.6*vFace.x); float n=lie>0.?0.:length(go); vec2 e=n>.01?go/n:vec2(1.,0.),s=position.xy*vec2((wall?1.:1.5)*R+.5*n,R); ${t?"":"if(lie>0.){ e=runs; s=position.xy*(vec2(1.5*R,R)+half2); }"} vec2 on=at/(uPx.y*.11); vFlaw=vec3(slow(on),slow(on+19.7),slow(on+47.3)); float few=smoothstep(.25,1.,most/${Ri}); /* a weak or a far lamp has its rim and nothing else */ vGlow=wall||few<=0.?vec4(0.,1.,0.,0.):few*vec4(most,R/few,uLook.y*lit*uFocus*uFocus*own/parts,uLook.z*lit*5.*own/parts); vAt=e*s.x+vec2(-e.y,e.x)*s.y; vGo=go; vSize=vec4(core,lie>0.?-${He.toFixed(1)}*all:wide,lie>0.?k:k/(1.+.64*n/core),kw/(1.+.64*n/max(wide,.01))); vTone=vec4(Tone.rgb,seen);
    gl_Position=vec4((at+vAt)*uPx.zw*2.-1.,0.,1.); }`,zl=`${bt} in vec2 vAt; /* v of the passes is not used */ flat in vec2 vGo; flat in vec4 vTone; flat in vec4 vSize; flat in vec4 vGlow; flat in vec3 vFlaw; flat in vec3 vLine; flat in vec4 vSee; flat in vec3 vFace; flat in vec4 vBend0,vBend1,vBend2,vBend3; uniform float uFocus;
  float upto(float t){ return t*pow(1.+pow(abs(t),${Si.toFixed(3)}),-${(1/Si).toFixed(4)}); } /* LINE: how much of an endless one lies on this side of here, -1 to 1 */
  float dice1(float n){ return fract(sin(n*12.9898)*43758.5453); }
  /* BENDS: the nearest place of a line: q: from there to here, u: how far along it that is, w: how far off it is, beside it. Before its first point and beyond its last one it goes on straight */
  void piece(vec2 a,vec2 b,bool first,bool last,inout float run,inout float best,inout vec2 q,inout float u,inout float w){ vec2 e=b-a,o=vAt-a; float l=length(e); if(l<=0.) return; e/=l; float t=dot(o,e),c=clamp(t,0.,l); vec2 n=o-e*c; float d=dot(n,n); if(d<best){ best=d; q=n; bool on=t<0.?first:t>l?last:true; u=run+(on?t:c); w=on?abs(dot(o,vec2(-e.y,e.x))):sqrt(d); } run+=l; }
  void main(){ float n=dot(vGo,vGo),lie=0.,u0=0.,u1=0.,w1=0.; vec2 q; bool bent=vLine.x>0.; if(bent){ lie=vGo.x; int m=int(abs(vGo.y)); bool ring=vGo.y<0.; float run=0.,best=1e12; piece(vBend0.xy,vBend0.zw,!ring,m==2&&!ring,run,best,q,u0,w1); if(m>2){ piece(vBend0.zw,vBend1.xy,false,m==3&&!ring,run,best,q,u0,w1); piece(vBend1.xy,vBend1.zw,false,m==4&&!ring,run,best,q,u0,w1); piece(vBend1.zw,vBend2.xy,false,m==5&&!ring,run,best,q,u0,w1); piece(vBend2.xy,vBend2.zw,false,m==6&&!ring,run,best,q,u0,w1); piece(vBend2.zw,vBend3.xy,false,m==7&&!ring,run,best,q,u0,w1); piece(vBend3.xy,vBend3.zw,false,!ring,run,best,q,u0,w1); } u0-=.5*lie; u1=ring?0.:u0; /* a ring has no ends */ }
    else q=vAt-(n>1e-4?vGo*clamp(dot(vAt,vGo)/n,-.5,.5):vec2(0.)); float r=length(q),a=r/vSize.x,b=a/${He.toFixed(1)},w=vSize.y>0.?r/vSize.y:1.,rim=max(0.,1.-b*b),edge=max(0.,1.-w);
    float light=vSize.z*${st.toFixed(1)}/(1.+${st.toFixed(1)}*pow(a,${(1/Ce).toFixed(3)}))*rim*rim+vSize.w*(.75*exp(-40.*w*w)+.3*exp(-7.*w*w))*edge*edge;
    float see=1.; if(bent){ float out1=max(0.,1.-r*r/(vSize.y*vSize.y)) /* its rim goes as far as that of one lamp with all its light */,g=w1/vSize.x,broad=${Rl("g")},B=.5*broad*vSize.x; /* over the whole of it */ light=mix(light*vLine.y,vSize.z*vLine.x*${st.toFixed(1)}/(1.+${st.toFixed(1)}*pow(g,${(1/Ce).toFixed(3)}))*out1*out1*broad*.5*(upto((u1+.5*lie)/B)-upto((u1-.5*lie)/B)),vLine.z);
      vec4 on=max(vec4(0.),1.-abs(clamp((u0/lie+.45)/.3,0.,3.)-vec4(0.,1.,2.,3.))); see=dot(on,vSee); }
    if(vGlow.x>0.){ float deg=uFocus*${Ti.toFixed(6)},t=r/deg,R=vGlow.y,win=max(0.,1.-r*r/(R*R)),o1=vSize.x/deg; light+=vGlow.x*win*win*(lie>0.?(atan((.5*lie-u1)/(deg*sqrt(w1*w1/(deg*deg)+1.+o1*o1)))+atan((.5*lie+u1)/(deg*sqrt(w1*w1/(deg*deg)+1.+o1*o1))))*deg/(lie*sqrt(w1*w1/(deg*deg)+1.+o1*o1)):1./(t*t+1.+o1*o1));
      float x=abs(q.x)/deg,broad=max(.8,.45*vSize.x),y=q.y/max(.8,.45*vSize.x/(1.+1.2*x)),end=max(0.,1.-abs(q.x)/(1.5*R)); light+=vGlow.z*(.5+vFlaw.x)/(broad*deg*3.)*exp(-y*y)/(1.+2.2*x*x)*end*end; /* left and right, tapering */
      float u=(atan(q.y,q.x)/6.2831853+.5+.03*vFlaw.y)*17.,i=floor(u),off=(u-i-.3-.4*dice1(i+3.))*6.2831853/17.*r,h=mix(dice1(i),dice1(i+41.),vFlaw.z),fine=max(.8,.1*vSize.x); /* a needle in each of 17 sectors, most of them faint */
      light+=vGlow.w*h*h*h*exp(-off*off/(fine*fine))*.8/fine/(.25+t*t)*max(0.,1.-r/(.9*(.35+.65*h)*R)); }
    if(vFace.y>0.) light+=vFace.y*exp(-pow(r*r/(vFace.x*vFace.x),vFace.z)); light*=see; if(light<=.0008) discard; vec3 c=encode(filmOf(vTone.rgb*light*vTone.a)); /* channel by channel: the middle of a red lamp burns out towards orange, as on film */
    o=vec4(max(vec3(0.),c+(fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715))))-.5)/255.),1.); }`,Fi=e=>{e.setIndex(null),e.deleteAttribute("position"),e.dispose()};function gf(e=[],{most:t=e.length}={}){let o=()=>new Gt(new Float32Array(4*Math.max(1,t)),4),a=o(),n=o(),s=o(),r=o(),l=new Gt(new Float32Array(2*Math.max(1,t)),2),i=new Kt;i.setIndex(Ai),i.setAttribute("position",Li),i.setAttribute("aAt",a),i.setAttribute("aWay",n),i.setAttribute("aTone",s),i.setAttribute("aLong",r),i.setAttribute("aFace",l);let c=0,u=0,f=null,m=(h,p)=>{let v=f?.image;if(!v||h>=v.height){let y=new A(new Float32Array(4*le*(v?2*v.height:16)),le,v?2*v.height:16,P,B);v&&(y.image.data.set(v.data),f.dispose()),f=y}p.forEach((y,E)=>{f.image.data.set(y,4*(h*le+E)),f.image.data[4*(h*le+E)+3]=p.length}),f.needsUpdate=!0},d={geometry:i,visible:!0,unit:Do,km:new O(-1e9,1e9),get bends(){return f},range(h,p){d.km.set(h,p)},put(h){let p=Math.min(h.length,t),v=0,y=0,E=0;for(let x=0;x<p;x++){let{at:Q,to:ce,cd:ye,colour:De,spread:Po,half:ue=0,size:H=0,km:Pe=0,long:w,line:fe,face:ct=0,wide:$t=0}=h[x];ct>0?(l.setXY(x,$t,ct),y=x+1):x<u&&l.setXY(x,0,0),fe?(m(E++,fe),r.setXYZW(x,0,0,0,E),v=x+1):w?(r.setXYZW(x,w[0],w[1],w[2],0),v=x+1):x<c&&r.setXYZW(x,0,0,0,0),a.setXYZW(x,Q[0],Q[1],Q[2],Pe),n.setXYZW(x,ce[0],ce[1],ce[2],Po==="tube"?Math.max(ue,.01):-H),s.setXYZW(x,De[0],De[1],De[2],ye)}i.instanceCount=p;for(let x of[a,n,s])x.clearUpdateRanges(),x.addUpdateRange(0,4*p),x.needsUpdate=p>0;let b=Math.min(p,Math.max(v,c));b&&(r.clearUpdateRanges(),r.addUpdateRange(0,4*b),r.needsUpdate=!0),c=p<c?Math.max(v,c):v;let k=Math.min(p,Math.max(y,u));k&&(l.clearUpdateRanges(),l.addUpdateRange(0,2*k),l.needsUpdate=!0),u=p<u?Math.max(y,u):y},dispose(){_t.delete(d),Fi(i),f?.dispose()}};if(!e.length)for(let h of[a,n,s,r,l])h.setUsage($o);return d.put(e),_t.add(d),d}function wf({dots:e,cars:t,waves:o,beats:a,cd:n,red:s}){let r=t.length,l=new Float32Array(4*r),i=new Float32Array(4*r),c=new Float32Array(4*r),u=new Kt,f=new Float32Array(4*lt*Math.max(1,Math.ceil(e.length/4/lt)));f.set(e),t.forEach((h,p)=>{l.set([h.first,h.len,h.at,0],4*p),i.set([h.v,h.wave,h.brakes,h.from],4*p),c.set([...h.colour,h.lamps],4*p)}),u.setIndex(Ai),u.setAttribute("position",Li);for(let[h,p]of[["aAt",l],["aWay",i],["aTone",c]])u.setAttribute(h,new Gt(p,4));u.instanceCount=r;let m=new A(f,lt,f.length/4/lt,P,B);m.needsUpdate=!0;let d={geometry:u,visible:!0,unit:Do,km:new O(-1e9,1e9),flow:{uDots:m,uRun:new g(0,0,0,0),uCd:new g(n.side,n.beam,n.tail,n.brake),uRed:new g(...s,n.rise),waves:o,beats:a},run(h,p,v,y){d.flow.uRun.set(h,p,v,y)},dispose(){_t.delete(d),Fi(u),m.dispose()}};return _t.add(d),d}function yf(e,t,o){let a={uDepth:null,uLens:t,uPx:o,uSees:new de,uMove:new de,uEye:new R,uBlur:new O,uKm:new O,uOpen:1,uUnit:Do,uFocus:1,uLook:new R,uBends:Ua},n=(f,m)=>Z({...a,...f},zl,{transparent:!0,blending:Oe,blendEquation:Bt,blendSrc:Ee,blendDst:Xa,vertexShader:Sl(e,m)}),s=n(),r=s.uniforms,l=new Se(new Kt,s),i=new $e,c=null,u=f=>{if(!c){c=n({uDots:null,uRun:null,uCd:null,uRed:null},bl(f.waves,f.beats));for(let m in a)c.uniforms[m]=r[m]}for(let m of["uDots","uRun","uCd","uRed"])c.uniforms[m].value=f[m];return c.defines!==s.defines&&(c.defines=s.defines,c.needsUpdate=!0),c};return l.frustumCulled=!1,i.add(l),i.matrixWorldAutoUpdate=!1,{material:s,flows:u,draw(f,m,d,h){let p=0;for(let v of _t)!v.visible||!v.geometry.instanceCount||(p++||(r.uSees.value.copy(m.matrixWorldInverse),r.uEye.value.setFromMatrixPosition(m.matrixWorld),r.uMove.value.copy(d),r.uBlur.value.copy(h),r.uOpen.value=bi(),r.uLook.value.set(Na.veil,Na.streak,Na.needles),r.uFocus.value=o.y*m.projectionMatrix.elements[5]/2),l.geometry=v.geometry,r.uUnit.value=v.unit,r.uBends.value=v.bends??Ua,r.uKm.value.copy(v.km),l.material=v.flow?u(v.flow):s,l.material.uniformsNeedUpdate=!0,f.render(i,Fo));return p}}}export{Er as a,au as b,vu as c,T as d,fu as e,q as f,na as g,ia as h,oe as i,j,me as k,bt as l,du as m,po as n,hu as o,vo as p,yo as q,Du as r,Vu as s,Jn as t,ju as u,$s as v,Ku as w,Xu as x,ie as y,si as z,Vs as A,$n as B,Bn as C,Ys as D,Yu as E,re as F,Zu as G,Fo as H,ve as I,Wn as J,Z as K,rl as L,Qu as M,Ju as N,ef as O,tf as P,of as Q,Co as R,gi as S,bi as T,lf as U,dl as V,cf as W,uf as X,xf as Y,gf as Z,wf as _,yf as $};
