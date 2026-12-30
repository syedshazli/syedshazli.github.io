// Orthographic sphere projection using a NASA equirectangular image.
// Add locations to places.json as { "name": "...", "lat": 0, "lon": 0, "note": "..." }.
(() => {
  const canvas = document.querySelector("#earth");
  const ctx = canvas.getContext("2d", { alpha: true });
  const viewport = document.querySelector("#viewport");
  const status = document.querySelector("#status");
  const detail = document.querySelector("#detail");
  const picker = document.querySelector("#places");
  const motion = document.querySelector("#motion");
  const rad = Math.PI / 180;
  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
  const wrap = v => ((v + Math.PI) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI) - Math.PI;
  let longitude = -95 * rad, latitude = 20 * rad, zoom = 1;
  let paused = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  let size = 400, radius = 0, sphere = [], frame, pixels, source, w, h;
  let entries = [], markers = [], selected = -1, pointer = null, dirty = true;
  let last = 0, visible = true;
  const setMotion = () => {
    motion.textContent = paused ? "▶" : "Ⅱ";
    motion.setAttribute("aria-pressed", String(paused));
    motion.setAttribute("aria-label", paused ? "Resume rotation" : "Pause rotation");
    motion.title = paused ? "Resume rotation" : "Pause rotation";
  };
  const stop = () => { paused = true; setMotion(); };
  function rebuild() {
    const box = viewport.getBoundingClientRect();
    const displaySize = Math.floor(Math.min(box.width, box.height));
    if (displaySize < 10) return;
    viewport.style.setProperty("--canvas-size", displaySize + "px");
    size = Math.min(480, Math.max(230, displaySize));
    canvas.width = canvas.height = size;
    frame = ctx.createImageData(size, size);
    pixels = frame.data;
    radius = size * 0.447 * zoom;
    sphere = [];
    for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
      const sx = (x + .5 - size/2) / radius, sy = (size/2 - y - .5) / radius;
      const rr = sx*sx + sy*sy;
      if (rr > 1) continue;
      const z = Math.sqrt(1 - rr);
      const light = .58 + .42 * Math.max(0, (-.4*sx + .5*sy + .77*z));
      const rim = Math.pow(1-z, 3);
      sphere.push([4*(y*size+x), sx, sy, z, light, rim]);
    }
    dirty = true;
  }
  function project(lat, lon) {
    const delta = lon-longitude;
    const x = Math.cos(lat)*Math.sin(delta);
    const y = Math.cos(latitude)*Math.sin(lat)-Math.sin(latitude)*Math.cos(lat)*Math.cos(delta);
    const z = Math.sin(latitude)*Math.sin(lat)+Math.cos(latitude)*Math.cos(lat)*Math.cos(delta);
    return {x,y,z};
  }
  function draw() {
    if (!source || !frame) return;
    const sin = Math.sin(latitude), cos = Math.cos(latitude);
    for (const [i,x,y,z,light,rim] of sphere) {
      const lat = Math.asin(clamp(y*cos+z*sin,-1,1));
      const lon = wrap(longitude+Math.atan2(x,z*cos-y*sin));
      const tx = Math.min(w-1,Math.floor((lon+Math.PI)/(2*Math.PI)*w));
      const ty = clamp(Math.floor((Math.PI/2-lat)/Math.PI*h),0,h-1);
      const j = (ty*w+tx)*4;
      pixels[i]=source[j]*light+rim*18;
      pixels[i+1]=source[j+1]*light+rim*56;
      pixels[i+2]=source[j+2]*light+rim*108;
      pixels[i+3]=255;
    }
    ctx.putImageData(frame,0,0);
    const box=canvas.getBoundingClientRect(), outer=viewport.getBoundingClientRect(), scale=box.width/size;
    const projected = [];
    markers.forEach((marker,i) => {
      const place=entries[i], p=project(place.lat*rad,place.lon*rad);
      const mx=box.left-outer.left+box.width/2+p.x*radius*scale;
      const my=box.top-outer.top+box.height/2-p.y*radius*scale;
      marker.hidden=p.z<.035 || mx<12 || mx>outer.width-12 || my<12 || my>outer.height-12;
      marker.style.left=mx+"px";
      marker.style.top=my+"px";
      if (!marker.hidden) projected.push({marker, i, mx, my});
    });
    // Keep pins clickable, but show only labels that fit without collisions.
    const labels = [];
    projected.sort((a,b)=>Number(b.i===selected)-Number(a.i===selected));
    for (const {marker,i,mx,my} of projected) {
      const labelWidth = Math.max(36, entries[i].name.length*6+8);
      const left = mx+labelWidth+10 > outer.width;
      const l = left ? mx-labelWidth-9 : mx+9, r = l+labelWidth;
      const top = my-9, bottom = my+9;
      const fits = l>=0 && r<=outer.width && !labels.some(q=>l<q.r+3 && r>q.l-3 && top<q.bottom+3 && bottom>q.top-3);
      marker.classList.toggle("label-left",left);
      marker.classList.toggle("label-visible",fits || i===selected);
      if (fits || i===selected) labels.push({l,r,top,bottom});
    }
  }
  function tick(now) {
    if (visible && source && now-last>38) {
      if (!paused && !pointer) {
        longitude=wrap(longitude+Math.min(now-last,90)*.000055);
        dirty=true;
      }
      if (dirty) { draw(); dirty=false; }
      last=now;
    }
    requestAnimationFrame(tick);
  }
  function scaleBy(factor) { stop(); zoom=clamp(zoom*factor,.75,1.6); rebuild(); }
  function turn(dx,dy) { stop(); longitude=wrap(longitude+dx); latitude=clamp(latitude+dy,-1.45,1.45); dirty=true; }
  function choose(i) {
    if (!entries[i]) return;
    selected=i;
    stop();
    longitude=entries[i].lon*rad;
    latitude=clamp(entries[i].lat*rad,-1.45,1.45);
    detail.textContent=entries[i].name+(entries[i].note ? " · "+entries[i].note : "");
    picker.value=String(i);
    markers.forEach((m,j)=>m.classList.toggle("selected",j===i));
    dirty=true;
  }
  document.querySelector("#in").addEventListener("click",()=>scaleBy(1.2));
  document.querySelector("#out").addEventListener("click",()=>scaleBy(1/1.2));
  document.querySelector("#reset").addEventListener("click",()=>{
    stop(); longitude=-95*rad; latitude=20*rad; zoom=1; selected=-1; picker.value="";
    markers.forEach(m=>m.classList.remove("selected"));
    detail.textContent=entries.length ? "Select a destination to explore." : "More destinations coming soon.";
    rebuild();
  });
  motion.addEventListener("click",()=>{paused=!paused;setMotion();});
  picker.addEventListener("change",()=>{if(picker.value!=="")choose(Number(picker.value));});
  canvas.addEventListener("pointerdown",e=>{
    if (e.button!==0) return;
    stop(); pointer={id:e.pointerId,x:e.clientX,y:e.clientY}; canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener("pointermove",e=>{
    if(!pointer||pointer.id!==e.pointerId)return;
    const speed=2.6/canvas.getBoundingClientRect().width/zoom;
    turn(-(e.clientX-pointer.x)*speed,(e.clientY-pointer.y)*speed);
    pointer.x=e.clientX;pointer.y=e.clientY;
  });
  const release=e=>{if(pointer?.id===e.pointerId) pointer=null;};
  canvas.addEventListener("pointerup",release);canvas.addEventListener("pointercancel",release);canvas.addEventListener("lostpointercapture",release);
  canvas.addEventListener("wheel",e=>{if(!e.ctrlKey)return;e.preventDefault();scaleBy(Math.exp(-e.deltaY*.002));},{passive:false});
  canvas.addEventListener("keydown",e=>{
    const actions={ArrowLeft:()=>turn(-.18,0),ArrowRight:()=>turn(.18,0),ArrowUp:()=>turn(0,.18),ArrowDown:()=>turn(0,-.18),"+":()=>scaleBy(1.2),"=":()=>scaleBy(1.2),"-":()=>scaleBy(1/1.2),Home:()=>document.querySelector("#reset").click()};
    if(actions[e.key]){e.preventDefault();actions[e.key]();}
  });
  setMotion();
  new ResizeObserver(rebuild).observe(viewport);
  new IntersectionObserver(items=>{visible=items[0].isIntersecting;if(visible)dirty=true;}).observe(viewport);
  window.addEventListener("visibilitychange",()=>{dirty=true;});
  fetch("places.json").then(r=>{if(!r.ok)throw Error("Places not available");return r.json();}).then(list=>{
    entries=list.filter(p=>typeof p.name==="string" && Number.isFinite(p.lat) && Number.isFinite(p.lon) && Math.abs(p.lat)<=90 && Math.abs(p.lon)<=180);
    if(!entries.length)return;
    picker.closest("label").hidden=false;
    detail.textContent="Select a destination to explore.";
    entries.forEach((p,i)=>{
      const option=document.createElement("option");option.value=i;option.textContent=p.name;picker.append(option);
      const marker=document.createElement("button");marker.className="marker";marker.type="button";marker.hidden=true;marker.setAttribute("aria-label","Explore "+p.name);
      const label=document.createElement("span");label.textContent=p.name;marker.append(label);marker.addEventListener("click",()=>choose(i));
      document.querySelector("#markers").append(marker);markers.push(marker);
    });
    dirty=true;
  }).catch(()=>{detail.textContent="Destinations are temporarily unavailable.";});
  const image=new Image();
  image.onload=()=>{
    const buffer=document.createElement("canvas");w=buffer.width=image.width;h=buffer.height=image.height;
    const bctx=buffer.getContext("2d",{willReadFrequently:true});bctx.drawImage(image,0,0);source=bctx.getImageData(0,0,w,h).data;
    status.hidden=true;rebuild();requestAnimationFrame(tick);
  };
  image.onerror=()=>{status.textContent="Earth imagery is temporarily unavailable.";};
  image.src="earth.webp";
})();
