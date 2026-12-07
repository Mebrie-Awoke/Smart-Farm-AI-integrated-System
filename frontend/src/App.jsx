import { useEffect, useMemo, useState } from "react";
import { Link, NavLink, Navigate, Route, Routes, useLocation } from "react-router-dom";
import { Line } from "react-chartjs-2";
import { Chart as ChartJS, CategoryScale, LinearScale, PointElement, LineElement, Title, Tooltip, Legend } from "chart.js";
import { apiRequest, API_BASE } from "./api.js";
ChartJS.register(CategoryScale, LinearScale, PointElement, LineElement, Title, Tooltip, Legend);

const nav = [["/","Home"],["/recommend","Recommend Crop"],["/fertilizer","Fertilizer"],["/disease","Disease"],["/climate","Climate"],["/guide","Crop Guide"]];
function Header(){
 const [menuOpen,setMenuOpen]=useState(false);
 const closeMenu=()=>setMenuOpen(false);
 return <header className="site-header">
  <nav className="site-nav" aria-label="Main navigation">
   <Link to="/" className="logo" aria-label="Smart Farm home" onClick={closeMenu}><i className="fas fa-leaf"/> <span>Smart Farm</span></Link>
   <button className="navbar-toggle" type="button" aria-label={menuOpen?"Close navigation menu":"Open navigation menu"} aria-expanded={menuOpen} aria-controls="primary-navigation" onClick={()=>setMenuOpen(v=>!v)}>
    <i className={menuOpen?"fas fa-times":"fas fa-bars"}/>
   </button>
   <ul id="primary-navigation" className={`nav-links${menuOpen?" is-open":""}`}>
    {nav.map(([to,label])=><li key={to}><NavLink to={to} end={to==="/"} onClick={closeMenu}>{label}</NavLink></li>)}
   </ul>
  </nav>
 </header>
}
function Footer(){return <footer><div className="footer-content"><div className="footer-section"><h3>About Smart Farm</h3><p>Revolutionizing agriculture with AI-driven insights for better yields and sustainable farming.</p><div className="social-icons"><a href="#" className="social-link"><i className="fab fa-facebook-f"/></a><a href="#" className="social-link"><i className="fab fa-twitter"/></a><a href="#" className="social-link"><i className="fab fa-instagram"/></a><a href="#" className="social-link"><i className="fab fa-linkedin-in"/></a></div></div><div className="footer-section"><h3>Quick Links</h3><ul className="footer-links">{nav.slice(0,6).map(([to,label])=><li key={to}><Link to={to}><i className="fas fa-chevron-right"/> {label}</Link></li>)}</ul></div><div className="footer-section"><h3>Contact Us</h3><ul className="footer-links"><li><a href="mailto:mebrie824@gmail.com"><i className="fas fa-envelope"/> mebrie824@gmail.com</a></li><li><a href="tel:+251922545447"><i className="fas fa-phone"/> +251922545447</a></li><li><span><i className="fas fa-map-marker-alt"/> Arat Kilo, Addis Ababa, Ethiopia</span></li></ul></div></div><div className="copyright">© 2026 Smart Farm Intelligence. All Rights Reserved.</div></footer>}
function Result({state}){
 if(!state)return null;
 const result=String(state.data?.prediction||"");
 const explanation=state.data?.ai_explanation;
 const explanationUnavailable=state.data?.explanation_status!=="generated"||!explanation;
 const explanationFallback="Your prediction is ready, but the explanation service is temporarily unavailable. The prediction itself has not been affected. Please try again later.";
 const parseSections=value=>{
  const normalized=String(value||"").replace(/\\r/g,"").replace(/\\*\\*/g,"").trim();
  const headingPattern=/^(Why the model returned this result|Practical farming advice|Important caution)\\s*:?\\s*$/gim;
  const matches=[...normalized.matchAll(headingPattern)];
  if(!matches.length)return normalized?[{title:"Analysis and guidance",body:normalized}]:[];
  return matches.map((match,index)=>({
   title:match[1],
   body:normalized.slice(match.index+match[0].length,index+1<matches.length?matches[index+1].index:normalized.length).trim()
  })).filter(section=>section.body);
 };
 const sections=explanationUnavailable?[]:parseSections(explanation);
 const neutralPanel={backgroundColor:"#f4f7f8",color:"#263238",border:"1px solid #e2e8eb",borderRadius:10,padding:16};
 const sectionList=()=>explanationUnavailable?<p style={{lineHeight:1.65,margin:0}}>{explanationFallback}</p>:sections.map((section,index)=><div key={index} style={{marginBottom:16}}>
  <strong style={{display:"block",color:"#263238",marginBottom:6}}>{section.title}</strong>
  <p style={{margin:0,lineHeight:1.7,whiteSpace:"pre-wrap",color:"#263238"}}>{section.body}</p>
 </div>);
 return <div className="result" style={{display:"block",...neutralPanel}}>
  {state.error?<>Error: {state.error}</>:state.kind==="disease"?
   <div style={{textAlign:"left",color:"#263238"}}>
    <p style={{marginBottom:6,color:"#52616b",fontSize:".9rem"}}>Disease screening result</p>
    <h3 style={{marginTop:0,marginBottom:12,fontSize:"1.65rem",color:"#1f2933"}}>{result.replace("___"," — ").replace(/_/g," ")}</h3>
    <p style={{marginTop:0,marginBottom:20,color:"#52616b"}}>Model confidence: <strong style={{color:"#263238"}}>{state.data.confidence}%</strong></p>
    <div>{sectionList()}</div>
    <p style={{marginTop:18,marginBottom:0,fontSize:".86rem",lineHeight:1.6,color:"#52616b"}}>This result is an initial screening from the trained CNN model, not a confirmed diagnosis. Image quality and visible symptoms can affect the prediction. Have a local agricultural expert confirm the disease before choosing or applying treatment.</p>
   </div>:
   <div style={{textAlign:"left",color:"#263238"}}>
    <p style={{marginBottom:6,color:"#52616b"}}>{state.kind==="fertilizer"?"Recommended fertilizer":"Recommended crop"}</p>
    <h3 style={{marginTop:0,marginBottom:18,fontSize:"1.8rem",color:"#1f2933"}}>{result}</h3>
    <div>{sectionList()}</div>
    <p style={{marginTop:16,marginBottom:0,fontSize:".86rem",lineHeight:1.6,color:"#52616b"}}>This recommendation is generated by the trained machine-learning model. The explanation provides additional decision support; confirm important decisions with soil testing and local agricultural guidance.</p>
   </div>}
 </div>
}
function PredictionForm({kind,title,description,fields,defaults,submitLabel,image=false}){const [values,setValues]=useState(defaults),[file,setFile]=useState(null),[preview,setPreview]=useState(""),[busy,setBusy]=useState(false),[result,setResult]=useState(null);async function submit(e){e.preventDefault();setBusy(true);setResult(null);try{let body,headers,formValues=null;if(kind==="disease"){if(!file)throw new Error("Please select a plant-leaf image.");body=new FormData();body.append("image",file)}else{formValues=Object.fromEntries(new FormData(e.currentTarget).entries());if(kind==="fertilizer"&&(!String(formValues.soil_type||"").trim()||!String(formValues.crop_type||"").trim()))throw new Error("Choose a soil type and crop type from the dropdowns before submitting.");body=JSON.stringify(formValues);headers={"Content-Type":"application/json"}}const data=await apiRequest("/predict/"+kind,{method:"POST",body,headers});setResult({kind,data,inputs:kind==="disease"?null:formValues})}catch(err){setResult({error:err.message})}finally{setBusy(false)}}function pickFile(e){const selected=e.target.files?.[0]||null;setFile(selected);setPreview(selected?URL.createObjectURL(selected):"")}return <div className="container"><div className="section-title-center reveal"><h2>{title}</h2>{description&&<p>{description}</p>}</div>{image&&<div className="section-title-center m-bottom-30 reveal"><img src={`${API_BASE}/images/soil.jpg`} alt="Soil Analysis" className="hero-img" onError={e=>{e.currentTarget.src="https://images.unsplash.com/photo-1625246333195-78d9c38ad449?w=800&h=400&fit=crop"}}/></div>}<div className="form-container reveal"><form onSubmit={submit}>{kind==="disease"?<><div className="form-group section-title-center"><label htmlFor="file-upload" className="upload-label"><i className="fas fa-camera fa-3x spinner-icon m-bottom-20"/><br/><span>Click to Upload Plant Leaf Image</span></label><input id="file-upload" type="file" name="image" accept="image/*" onChange={pickFile} style={{display:"none"}}/></div><div className="section-title-center m-bottom-20">{preview&&<img src={preview} alt="Image Preview" className="preview-img" style={{display:"block"}}/>}</div></>:<div className={kind==="fertilizer"?"":fields.length>=6?"grid-2":""}>{fields.map(f=><div className="form-group" key={f.name}><label htmlFor={f.name}>{f.label}</label>{f.options?<select id={f.name} name={f.name} className="form-control" value={values[f.name]} onChange={e=>setValues(v=>({...v,[f.name]:e.target.value}))}>{f.options.map(o=><option key={o} value={o}>{o}</option>)}</select>:<input id={f.name} name={f.name} type="number" step={f.step||"any"} required className="form-control" value={values[f.name]} onChange={e=>setValues(v=>({...v,[f.name]:e.target.value}))}/>}</div>)}</div>}<button type="submit" className="btn-submit" disabled={busy}>{busy?"Analyzing...":submitLabel}</button></form>{kind==="disease"&&<p className="section-title-center" style={{fontSize:"0.9rem",color:"#666",marginTop:12}}>This is an initial AI screening result, not a confirmed diagnosis. Image quality and crop coverage affect predictions. Confirm treatment decisions with a local agricultural expert.</p>}<Result state={result}/></div></div>}
const recommendFields=[["N","Nitrogen (N)"],["P","Phosphorus (P)"],["K","Potassium (K)"],["temperature","Temp (°C)","0.1"],["humidity","Humidity (%)","0.1"],["ph","Soil pH","0.1"],["rainfall","Rainfall (mm)","0.1"]].map(([name,label,step])=>({name,label,step}));
const fertilizerFields=[{name:"temperature",label:"Temperature (°C)",step:"0.1"},{name:"humidity",label:"Humidity (%)",step:"0.1"},{name:"moisture",label:"Moisture",step:"0.1"},{name:"soil_type",label:"Soil Type",options:["Sandy","Loamy","Black","Red","Clayey"]},{name:"crop_type",label:"Crop Type",options:["Maize","Sugarcane","Cotton","Tobacco","Paddy","Barley","Wheat","Millets","Oil seeds","Pulses","Ground Nuts"]},{name:"nitrogen",label:"Nitrogen"},{name:"potassium",label:"Potassium"},{name:"phosphorous",label:"Phosphorous"}];
function CropGuide({embedded=false}){const [query,setQuery]=useState(""),[data,setData]=useState(null),[busy,setBusy]=useState(false),[error,setError]=useState("");async function search(e){e.preventDefault();if(!query.trim())return;setBusy(true);setData(null);setError("");try{setData(await apiRequest("/guide?crop="+encodeURIComponent(query.trim())))}catch(err){setError(err.message)}finally{setBusy(false)}}const sections=data?[["Ideal Conditions",data.ideal_conditions],["Planting",data.planting_tips],["Care & Maintenance",data.care_maintenance],["Harvesting",data.harvesting],["Common Diseases",data.diseases]]:[];function list(value){if(Array.isArray(value))return value.map((v,i)=><li key={i}>{String(v)}</li>);if(value&&typeof value==="object")return Object.entries(value).map(([k,v])=><li key={k}><strong>{k}:</strong> {String(v)}</li>);return value?<li>{String(value)}</li>:null}return <div className={embedded?"crop-guide-section reveal":"container crop-guide-section"}><div className="section-title-center"><h2><i className="fas fa-book-open"/> Crop Cultivation Guide</h2><p>Search Ethiopian and other crops (e.g., Teff, Maize, Wheat, Sorghum, Enset, Coffee) for cultivation advice.</p></div><form className="guide-search" onSubmit={search}><div className="search-box"><input value={query} onChange={e=>setQuery(e.target.value)} placeholder="Search crops: teff, maize, sorghum, enset..."/><button className="search-btn" aria-label="Search crop"><i className="fas fa-search"/></button></div></form>{busy&&<div id="loading" style={{display:"block"}}><i className="fas fa-spinner fa-spin fa-2x spinner-icon"/></div>}{error&&<p className="error-msg">{error}</p>}{data&&<div className="guide-result" style={{display:"block"}}><div className="guide-header"><div className="guide-crop-header"><h2>{query}</h2><small>{data.scientific_name}</small></div><i className="fas fa-seedling fa-2x"/></div><div className="guide-body"><p className="guide-description">{data.description}</p><div className="info-grid">{sections.map(([name,items])=><div className="info-card" key={name}><h4>{name}</h4><ul className="tips-list">{list(items)}</ul></div>)}</div></div></div>}</div>}
function Climate(){const [rows,setRows]=useState([]),[error,setError]=useState("");useEffect(()=>{apiRequest("/climate-data").then(setRows).catch(e=>setError(e.message))},[]);const data=useMemo(()=>({labels:rows.map(x=>x.Year),datasets:[{label:"Avg Temp (°C)",data:rows.map(x=>x.Average_Temperature_C),borderColor:"#ff9800",yAxisID:"y"},{label:"Precipitation (mm)",data:rows.map(x=>x.Total_Precipitation_mm),borderColor:"#2196f3",yAxisID:"y1"}]}),[rows]);return <div className="container"><div className="section-title-center reveal"><h2>Historical Climate Impact</h2><p>Visualize climate trends and their impact on agriculture over the years.</p></div><div className="chart-container reveal">{error?<p className="error-msg">{error}</p>:rows.length?<Line data={data} options={{responsive:true,interaction:{mode:"index",intersect:false},scales:{y:{type:"linear",display:true,position:"left",title:{display:true,text:"Temperature (°C)"}},y1:{type:"linear",display:true,position:"right",title:{display:true,text:"Precipitation (mm)"},grid:{drawOnChartArea:false}}}}}/>:<p>Loading climate data...</p>}</div></div>}
function Home(){return <div className="container"><div className="hero reveal"><h1>Welcome to Smart Farm Intelligence</h1><p>Leveraging AI and Data Science to revolutionize agriculture.</p></div><CropGuide embedded/><div className="features reveal"><div className="feature-card"><i className="fas fa-seedling fa-3x feature-icon"/><h3>Fertilizer Recommendation</h3><p>Get AI-powered recommendations for the best fertilizer based on your soil composition.</p><Link to="/fertilizer" className="feature-btn">Get Recommendation</Link></div><div className="feature-card"><i className="fas fa-notes-medical fa-3x feature-icon"/><h3>Disease Risk Analysis</h3><p>Analyze plant leaf images to identify possible diseases and receive guidance.</p><Link to="/disease" className="feature-btn">Check Plant Health</Link></div><div className="feature-card"><i className="fas fa-cloud-sun-rain fa-3x feature-icon"/><h3>Climate Insights</h3><p>Visualize climatic trends and their impact on agriculture over the years.</p><Link to="/climate" className="feature-btn">View Trends</Link></div></div><div className="notes-section reveal"><div className="section-title-center"><h2><i className="fas fa-lightbulb"/> Smart Farm Insights</h2><p>Learn more about how technology is transforming modern agriculture.</p></div><div className="notes-grid"><div className="note-card"><h3><i className="fas fa-hand-holding-seedling"/> Sustainable Practices</h3><p>Smart farming promotes sustainability by optimizing resource use. Through precision irrigation and targeted fertilization, farmers can reduce waste, maintain soil health, and ensure long-term environmental balance.</p></div><div className="note-card"><h3><i className="fas fa-brain"/> AI-Driven Intelligence</h3><p>Artificial Intelligence analyzes data—from weather patterns to soil chemistry—to provide actionable insights. This helps in early disease detection and predicting optimal harvest times.</p></div><div className="note-card"><h3><i className="fas fa-microchip"/> The Future: IoT & Rural Connectivity</h3><p>The integration of IoT sensors and automated machinery is bridging the gap between traditional farming and technology. Real-time monitoring allows farmers to manage their crops from anywhere.</p></div></div></div></div>}
function renderChatInline(text) {
  const parts = String(text).split(/(\*\*[^*]+\*\*|__[^_]+__)/g);
  return parts.map((part, index) => {
    const bold = (part.startsWith("**") && part.endsWith("**")) || (part.startsWith("__") && part.endsWith("__"));
    return bold ? <strong key={index}>{part.slice(2, -2)}</strong> : part;
  });
}
function ChatMessage({item}) {
  if (item.sender === "user") return item.text;
  const lines = String(item.text || "").replace(/\r/g, "").split("\n");
  const blocks = [];
  let paragraph = [];
  let list = [];
  let listType = "";
  const flushParagraph = () => {
    if (paragraph.length) {
      blocks.push(<p key={"p" + blocks.length}>{renderChatInline(paragraph.join(" "))}</p>);
      paragraph = [];
    }
  };
  const flushList = () => {
    if (list.length) {
      const Tag = listType === "number" ? "ol" : "ul";
      blocks.push(<Tag key={"l" + blocks.length}>{list.map((entry, i) => <li key={i}>{renderChatInline(entry)}</li>)}</Tag>);
      list = [];
      listType = "";
    }
  };
  lines.forEach((rawLine) => {
    const line = rawLine.trim();
    if (!line) { flushParagraph(); flushList(); return; }
    const heading = line.match(/^#{1,3}\s+(.+)$/);
    const bullet = line.match(/^(?:[-*•])\s+(.+)$/);
    const numbered = line.match(/^\d+[.)]\s+(.+)$/);
    if (heading) {
      flushParagraph(); flushList();
      blocks.push(<h4 key={"h" + blocks.length}>{renderChatInline(heading[1])}</h4>);
    } else if (bullet || numbered) {
      flushParagraph();
      const nextType = numbered ? "number" : "bullet";
      if (list.length && listType !== nextType) flushList();
      listType = nextType;
      list.push((bullet || numbered)[1]);
    } else {
      flushList();
      paragraph.push(line);
    }
  });
  flushParagraph(); flushList();
  return <div className="chat-response">{blocks}</div>;
}
function ChatAssistant(){const [open,setOpen]=useState(false),[messages,setMessages]=useState([{text:"Hello! I'm SmartFarm AI, developed by the SmartFarm AI development team. I can help with crops, soil, fertilizer, irrigation, and plant health. What would you like to know?",sender:"bot"}]),[message,setMessage]=useState(""),[busy,setBusy]=useState(false);async function send(e){e.preventDefault();const value=message.trim();if(!value||busy)return;setMessages(m=>[...m,{text:value,sender:"user"}]);setMessage("");setBusy(true);try{const data=await apiRequest("/chat",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({message:value})});setMessages(m=>[...m,{text:data.response,sender:"bot"}])}catch(err){setMessages(m=>[...m,{text:err?.message||"The Farm Assistant is temporarily unavailable. Please try again.",sender:"bot"}])}finally{setBusy(false)}}return <><div className="chat-widget"><button className="chat-btn" onClick={()=>setOpen(v=>!v)}><i className="fas fa-robot"/></button></div><div className="chat-window" style={{display:open?"flex":"none"}}><div className="chat-header"><span><i className="fas fa-seedling"/> SmartFarm AI</span><button className="chat-close" onClick={()=>setOpen(false)}>×</button></div><div className="chat-messages">{messages.map((m,i)=><div key={i} className={"message "+(m.sender==="user"?"user-message":"bot-message")}><ChatMessage item={m}/></div>)}{busy&&<div className="message bot-message">Analyzing...</div>}</div><form className="chat-input-area" onSubmit={send}><input className="chat-input" value={message} onChange={e=>setMessage(e.target.value)} placeholder="Type a message..." required/><button className="chat-send" disabled={busy}><i className="fas fa-paper-plane"/></button></form></div></>}
export default function App(){const location=useLocation();useEffect(()=>{window.scrollTo(0,0);const revealElements=document.querySelectorAll(".reveal");const revealOnScroll=()=>{const revealPoint=150;revealElements.forEach(element=>{if(element.getBoundingClientRect().top<window.innerHeight-revealPoint){element.classList.add("active")}})};revealOnScroll();window.addEventListener("scroll",revealOnScroll,{passive:true});return()=>window.removeEventListener("scroll",revealOnScroll)},[location.pathname]);return <><div className="bg-carousel"><div className="bg-carousel-item active" style={{backgroundImage:"url(/background.jpg)"}}/></div><Header/><Routes><Route path="/" element={<Home/>}/><Route path="/recommend" element={<PredictionForm kind="recommend-crop" title="Crop Recommendation AI" description="Enter your soil and climate details to find the best crop to grow." fields={recommendFields} defaults={{N:"90",P:"42",K:"43",temperature:"20.8",humidity:"82.0",ph:"6.5",rainfall:"202.9"}} submitLabel="Find Best Crop"/>}/><Route path="/fertilizer" element={<PredictionForm kind="fertilizer" title="Fertilizer Recommendation" description="Get AI-powered fertilizer recommendations based on your soil composition and crop type." fields={fertilizerFields} defaults={{temperature:"26.0",humidity:"52.0",moisture:"38.0",soil_type:"Sandy",crop_type:"Maize",nitrogen:"37",potassium:"0",phosphorous:"0"}} submitLabel="Recommend Fertilizer"/>}/><Route path="/disease" element={<><PredictionForm kind="disease" title="Disease Risk Analysis" description="Upload an image of your plant leaf to detect diseases and get recommendations." fields={[]} defaults={{}} submitLabel="Scan for Disease"/></>}/><Route path="/climate" element={<Climate/>}/><Route path="/guide" element={<CropGuide/>}/><Route path="/recommend.html" element={<Navigate to="/recommend" replace/>}/><Route path="/fertilizer.html" element={<Navigate to="/fertilizer" replace/>}/><Route path="/yield" element={<Navigate to="/" replace/>}/><Route path="/yield.html" element={<Navigate to="/" replace/>}/><Route path="/disease.html" element={<Navigate to="/disease" replace/>}/><Route path="/climate.html" element={<Navigate to="/climate" replace/>}/><Route path="/crop_guide.html" element={<Navigate to="/guide" replace/>}/><Route path="*" element={<div className="container"><h2>Page not found</h2><Link to="/">Return home</Link></div>}/></Routes><Footer/><ChatAssistant/></>}
