import json,os
S=json.load(open('experiments/2026-12-25_winclip-defect-memory-fusion/summary.json'))['mvtec']['16']
f=lambda n:[S[n][m]['mean'] for m in('image_auroc','seg_AUPRO@0.3','seg_AUPRO@0.05')]
o=[]; w=o.append
w(r"""\documentclass{article}
\usepackage{poster}
\newcommand{\sect}[5]{\at{#1}{#2}{#3}{\fs{43}\bfseries\color{ink}#4}\at[right]{#1}{#2+5}{#3}{\fs{25}\bfseries\color{muted}#5}}
\newcommand{\sectb}[5]{\at{#1}{#2}{#3}{\fs{34}\bfseries\color{ink}#4}\at[right]{#1}{#2+3}{#3}{\fs{23}\bfseries\color{muted}#5}}
\newcommand{\lbl}[4]{\at{#1}{#2}{#3}{\fs{24}\bfseries\color{ink}#4}}
\begin{document}
\begin{poster}
% Version 9: goal and vocabulary first, then each idea before its result, takeaway under the combined scores
\fill[night] (0,0) rectangle (594,70);\fill[night] (0,0) rectangle (197,841);
\titleat{22}{9}{400}{96}{white}{AnomalyDINO:}
\titleat{22}{45}{500}{51}{white}{Few-Shot Defect Detection, Localization and Classification}
\at[right]{350}{13}{150}{\fs{29}\color{white}\names}
\fill[white] (530,9) rectangle (572,51);\node[anchor=north west,inner sep=0] at (532,11) {\qrcode[height=38mm]{\repourl}};
\at[center]{516}{53}{70}{\fs{21}\bfseries\color{white}\faGithub\ GitHub project}""")
# ---------- left column
w(r"\at{22}{76}{168}{{\fs{46}\bfseries\color{white}The paper\par}{\fs{22}\color{white}AnomalyDINO, Damm et al., WACV 2025\par}}")
w(r"\at{22}{106.5}{172}{\fs{23}\color{white}\textbf{Goal:} find product defects after seeing only a few normal images (\textbf{\textit{k}-shot = \textit{k} images}), without training.\\\textbf{Data:} MVTec AD, and the harder MVTec AD 2.}")
steps=[("grid48.jpg","1. Memory bank",r"DINOv2 embedding of each \textbf{14 $\times$ 14 px} patch of the reference image. No training."),
("e_step2.jpg","2. Test image",r"Same encoder: 672 px gives 48 $\times$ 48 patches (448~px:~32~$\times$~32)."),
("e_step3.jpg","3. Nearest neighbor",r"Closest reference patch, by cosine similarity: \textbf{\color[HTML]{FF5A5A}0.40} for the broken glass, \textbf{\color[HTML]{12B76A}0.97} for the normal patch."),
("step_bottle_4.jpg","4. Anomaly map",r"Distance (1 $-$ cosine) of each patch, upsampled. Image score: mean of the top 1\,\% of patches.")]
y=154
for im,t,b in steps:
    w(rf"\img{{22}}{{{y}}}{{56}}{{{im}}}\at{{84}}{{{y}}}{{107}}{{{{\fs{{27}}\bfseries\color{{white}}{t}\par}}\vspace{{.5mm}}{{\fs{{23}}\color{{white}}{b}\par}}}}"); y+=58.5
y=390
w(rf"\at{{22}}{{{y}}}{{168}}{{\fs{{31}}\bfseries\color{{white}}Scores by method, MVTec AD (\%)}}")
y+=21
cx=(118,145,171)
def heads(y,t):
    w(rf"\at[center]{{{cx[0]-15}}}{{{y-9}}}{{30}}{{\fs{{18}}\bfseries\color{{glow}}Detection}}\at[center]{{{cx[1]-13}}}{{{y-9}}}{{53}}{{\fs{{18}}\bfseries\color{{glow}}Localization}}")
    w(rf"\at{{22}}{{{y+6}}}{{90}}{{\fs{{22}}\bfseries\color{{glow}}{t}}}")
    for c,h in zip(cx,(r"Image\\AUROC",r"AU-PRO\\30\,\%",r"AU-PRO\\5\,\%")): w(rf"\at[center]{{{c-13}}}{{{y-2}}}{{27}}{{\fs{{17}}\bfseries\color{{white}}{h}}}")
def rows(y,R):
    best=[max(r[1][i] or 0 for r in R) for i in range(3)]
    for n,v in R:
        w(rf"\draw[white!30!night,line width=.3mm] (22,{y-.6}) -- (189,{y-.6});\at{{22}}{{{y}}}{{100}}{{\fs{{21}}\color{{white}}{n}}}")
        for c,a,bb in zip(cx,v,best):
            t="--" if a is None else (rf"\bfseries\color{{glow}}{a:.1f}" if a==bb else f"{a:.1f}")
            w(rf"\at[center]{{{c-13}}}{{{y}}}{{27}}{{\fs{{22}}\color{{white}}{t}}}")
        y+=10.3
    return y
heads(y,"One-shot"); y=rows(y+16.5,[("PatchCore (paper)",(83.4,79.7,None)),("CLIP, images only",(90.0,86.6,61.6)),("WinCLIP+ (image + text)",(94.2,84.2,56.4)),("DINOv2, 672 px",(96.6,92.7,77.0))])
y+=3; heads(y,"16-shot") if 0 else w(rf"\at{{22}}{{{y}}}{{120}}{{\fs{{22}}\bfseries\color{{glow}}16-shot, DINOv2 at 448 px}}")
y=rows(y+10.5,[("WinCLIP+",f('clip+_full')),("DINOv2",f('dino')),("DINOv2 + WinCLIP+",f('fuse_normal_w0.5')),("DINOv2 + 4 defect images",f('dino_def0.25')),("Both + 4 defect images",f('fuse_def0.25_w0.5'))])
w(rf"\at{{22}}{{{y+.5}}}{{170}}{{\fs{{19}}\color{{white}}\textbf{{Image AUROC:}} defective vs normal images.\\\textbf{{AU-PRO:}} defect overlap up to 30 or 5\,\% false positives.}}")
y+=18; print('speed at',y)
w(rf"\at{{22}}{{{y}}}{{168}}{{\fs{{31}}\bfseries\color{{white}}Performance vs speed, same GPU}}\node[anchor=north west,inner sep=0] at (22,{y+14}) {{\includegraphics[width=168mm]{{v8_speed.pdf}}}};")
y+=108; print('grid at',y)
w(rf"\at{{22}}{{{y}}}{{172}}{{{{\fs{{31}}\bfseries\color{{white}}One-shot image AUROC\par}}\vspace{{-.5mm}}{{\fs{{22}}\color{{white}}DINOv2, 672 px, 15 MVTec AD categories (\%)\par}}}}"); y+=25
cat=[("Bottle",99.7),("Cable",92.7),("Hazelnut",97.5),("Metal~nut",99.9),("Tile",100),("Wood",98.0),("Transistor",90.9),("Pill",93.7),("Carpet",100),("Zipper",97.4),("Toothbrush",97.4),("Leather",100),("Screw",93.2),("Grid",99.1),("Capsule",90.2)]
s=31.4; dx=(168-5*s)/4; pitch=(834-y)/3
for i,(n,v) in enumerate(cat):
    x=22+(i%5)*(s+dx); yy=y+(i//5)*pitch
    w(rf"\img{{{x:.1f}}}{{{yy:.1f}}}{{{s}}}{{e_wall_{i+1:02d}.jpg}}\at[center]{{{x-3:.1f}}}{{{yy+s+.2:.1f}}}{{{s+6}}}{{{{\fs{{16}}\color{{white}}{n}\par}}\vspace{{-1mm}}{{\fs{{21}}\bfseries\color{{white}}{v:g}\par}}}}" if v==100 else rf"\img{{{x:.1f}}}{{{yy:.1f}}}{{{s}}}{{e_wall_{i+1:02d}.jpg}}\at[center]{{{x-3:.1f}}}{{{yy+s+.2:.1f}}}{{{s+6}}}{{{{\fs{{16}}\color{{white}}{n}\par}}\vspace{{-1mm}}{{\fs{{21}}\bfseries\color{{white}}{v:.1f}\par}}}}")
print('pitch',pitch)
# ---------- right column
X=208; W=364; c4=89.5; g=2
def crop(x,y,ww,h,f,dy=0,iw=None): w(rf"\begin{{scope}}\clip ({x},{y}) rectangle ++({ww},{h});\node[inner sep=0] at ({x+ww/2},{y+h/2+dy}) {{\includegraphics[width={iw or ww}mm]{{{f}}}}};\end{{scope}}")
y=76
w(rf"\sect{{{X}}}{{{y}}}{{{W}}}{{Defect detection and localization}}{{MVTec AD}}"); y+=20
for i,(t,fn) in enumerate([("Test image","p_crack.jpg"),("Anomaly map","step_hazelnut_4.jpg"),("Segment Anything (SAM)","step_hazelnut_5.jpg"),("SAM outline","step_hazelnut_6.jpg")]):
    x=X+i*(c4+g+.003); w(rf"\lab{{{x}}}{{{y}}}{{{c4}}}{{\color{{ink}}{t}}}"); crop(x,y+10,c4,56,fn)
y+=68
for i,(t,a,b) in enumerate([("Zipper: split teeth","p_zipper.jpg","zip_map.jpg"),("Tile: crack","p_tile.jpg","step_tile_4.jpg"),("Cable: missing wire","p_cable.jpg","cable_heat.jpg"),("Metal nut: scratch","p_nut_2.jpg","wall_04_heat.jpg")]):
    x=X+i*(c4+g); crop(x,y,44.3,38,a); crop(x+45.2,y,44.3,38,b); w(rf"\lbl{{{x}}}{{{y+38.7}}}{{{c4}}}{{{t}}}")
y+=54
w(rf"\sect{{{X}}}{{{y}}}{{{W}}}{{Defect classification and clustering}}{{MVTec AD}}"); y+=21
w(rf"\node[anchor=north west,inner sep=0] at ({X},{y}) {{\includegraphics[width=205mm,height=68mm,keepaspectratio]{{dots_wide.pdf}}}};\at[right]{{{X+112}}}{{{y+48}}}{{90}}{{\fs{{25}}\bfseries\color{{muted}}t-SNE map\\of 110 hazelnuts}}")
for i,(t,c,fn) in enumerate([("Normal","cgood","good_hazelnut.jpg"),("Crack","ccrack","p_h_crack.jpg"),("Cut","ccut","p_cut.jpg"),("Hole","chole","p_hole.jpg"),("Print","cprint","p_print.jpg")]):
    x=X+222+(i%3)*49 ; yy=y+(i//3)*36
    w(rf"\fill[{c}] ({x},{yy}) rectangle ++(44,35);"); crop(x+1.2,yy+1.2,41.6,23.8,fn); w(rf"\lab{{{x}}}{{{yy+25}}}{{44}}{{\color{{white}}{t}}}")
y+=73
w(rf"\at{{{X}}}{{{y}}}{{{W}}}{{\fs{{24}}\color{{ink}}\textbf{{One dot = one image}} (mean DINOv2 embedding of its most anomalous patches). \textbf{{With labels:}} logistic regression, \textbf{{88\,\%}} accuracy. \textbf{{Without labels:}} k-means \textbf{{76\,\%}} purity, e-means (Meta) 74\,\%.}}")
y+=27
w(rf"\sect{{{X}}}{{{y}}}{{{W}}}{{Robustness to lighting and scene complexity}}{{MVTec AD 2}}"); y+=20
h=32
w(rf"\lbl{{{X}}}{{{y}}}{{180}}{{Many objects: false positives}}\lbl{{{X+183}}}{{{y}}}{{185}}{{Busy pattern: defect localized}}"); y+=10.5
crop(X,y,c4,h,"e_wallplugs_regular.jpg",dy=18.5); crop(X+91.5,y,c4,h,"light_wallplugs_regular_map.jpg",dy=18.5)
crop(X+183,y,c4,h,"m_fabric_regular.jpg",dy=4); crop(X+274.5,y,c4,h,"light_fabric_regular_map.jpg",dy=4); y+=h+1.5
w(rf"\lbl{{{X}}}{{{y}}}{{{W}}}{{Tiny defects: under 0.03\,\% of the image area (with close-ups)}}"); y+=10.5
for i,fn in enumerate(["e_tiny_can.jpg","e_tiny_can_zoom.jpg","e_tiny_walnuts.jpg","m_tiny_walnuts_zoom.jpg"]): crop(X+i*91.5,y,c4,h,fn,dy=(4,0,0,0)[i])
y+=h+1.5
w(rf"\lbl{{{X}}}{{{y}}}{{{W}}}{{Illumination shift: defect still found, but false positives (white circle)}}"); y+=10.5
for i,(l,t) in enumerate([("regular","Regular"),("overexposed","Overexposed"),("underexposed","Underexposed"),("shift_1","Side light")]):
    x=X+i*91.5; crop(x,y,c4,h,f"e_walnuts_{l}.jpg",dy=-14); crop(x,y+h+1,c4,h,f"light_walnuts_{l}_map.jpg",dy=-14)
    w(rf"\node[anchor=north west,fill=night,inner sep=1mm] at ({x},{y}) {{\fs{{19}}\bfseries\color{{white}}{t}}};")
w(rf"\draw[white,line width=1mm] ({X+348.6},{y+h+1+h/2+1.25-4.3}) ellipse (14.4 and 13.6);")
y+=2*h+2.5
w(rf"\at{{{X}}}{{{y}}}{{{W}}}{{\fs{{24}}\color{{ink}}\textbf{{Still open:}} with a fixed threshold, false positives rise from \textbf{{3 to 24\,\%}} in the worst light (4-shot).}}")
y+=14; print('grey at',y); G=y
w(rf"\fill[black!6] (197,{y}) rectangle (594,841);"); y+=3
B=X+188
w(rf"\sectb{{{X}}}{{{y}}}{{176}}{{Memory bank of known defects}}{{}}\sectb{{{B}}}{{{y}}}{{176}}{{WinCLIP: image and text}}{{}}"); y+=14
for i,fn in enumerate(["cmp_nut_good_1.jpg","cmp_nut_good_2.jpg","e_nut_1.jpg","e_nut_3.jpg"]): crop(X+i*44.3,y,43,29,fn,dy=4.5*(i>1))
w(rf"\lab{{{X}}}{{{y+29.5}}}{{87.3}}{{\color{{ink}}Normal memory}}\lab{{{X+88.6}}}{{{y+29.5}}}{{87.3}}{{\color{{ink}}Defect memory}}")
crop(B,y,43,29,"p_leather.jpg"); crop(B+44.3,y,43,29,"cmp_leather_text.jpg")
w(rf"\lab{{{B}}}{{{y+29.5}}}{{43}}{{\color{{ink}}Test image}}\lab{{{B+44.3}}}{{{y+29.5}}}{{43}}{{\color{{ink}}Map}}")
w(rf"\at{{{B+91}}}{{{y-1}}}{{86}}{{\fs{{21}}\color{{ink}}\textbf{{0-shot:}} image compared with “damaged leather” and “flawless leather”.\\\textbf{{Few-shot (WinCLIP+):}} also with normal images.}}")
y+=40
w(rf"\at{{{X}}}{{{y}}}{{176}}{{\fs{{22}}\color{{ink}}\textbf{{4 defect images}} per category, not in the test.\\A patch close to a known defect scores higher.\\VisA, 16-shot: \textbf{{93.4 to 95.6\,\%}} image AUROC.}}"); y+=30
w(rf"\sectb{{{X}}}{{{y}}}{{{W}}}{{Combining DINOv2, WinCLIP and known defects}}{{DINOv2: 448 px}}"); y+=13
w(rf"\node[anchor=north west,inner sep=0] at ({X},{y}) {{\includegraphics[width=364mm]{{v9_shots.pdf}}}};"); y+=75
w(rf"\at{{{X}}}{{{y}}}{{{W}}}{{\fs{{23}}\color{{ink}}\textbf{{Best detection:}} both models averaged + 4 defect images (MVTec AD 2: \textbf{{75.4\,\%}}, DINOv2 alone: 71.2\,\%).\\\textbf{{Best localization:}} DINOv2 + 4 defect images (MVTec AD, AU-PRO 5\,\%: \textbf{{78.7\,\%}}, DINOv2 alone: 76.4\,\%).}}"); y+=22
w(rf"\sectb{{{X}}}{{{y}}}{{{W}}}{{Distillation for edge devices}}{{CNNs trained to copy DINOv2, no memory bank, FP16}}"); y+=15
for i,(t,fn,a,p) in enumerate([("Test image","p_crack.jpg","",""),("DINOv2","dist_teacher.jpg","98.1","92.3"),("ResNet18","dist_resnet18.jpg","86.4","80.6"),("MobileNetV3","dist_mobilenet.jpg","80.9","74.3")]):
    x=X+i*44.8; w(rf"\lab{{{x-2}}}{{{y}}}{{47}}{{\color{{ink}}{t}}}"); crop(x,y+10,43,43,fn)
    if a: w(rf"\at[center]{{{x-1}}}{{{y+54}}}{{45}}{{{{\fs{{27}}\bfseries\color{{ink}}{a}\par}}\vspace{{-1mm}}{{\fs{{27}}\bfseries\color{{ink}}{p}\par}}}}")
    else: w(rf"\at[right]{{{x}}}{{{y+55}}}{{42}}{{\fs{{19}}\color{{ink}}AUROC\\[2mm]AU-PRO 30\,\%}}")
w(rf"\node[anchor=north west,inner sep=0] at ({B},{y-1}) {{\includegraphics[width=176mm]{{v9_distill.pdf}}}};"); print('distill',y,'ends',y+81)
w(r"\end{poster}"); w(r"\end{document}")
open('poster/versions/v9.tex','w').write('\n'.join(o)+'\n')
