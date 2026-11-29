import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from scipy.integrate import solve_ivp

MU0 = 4 * np.pi * 1e-7
E_CHARGE = 1.602176634e-19
M_ELECTRON = 9.1093837015e-31

st.set_page_config(page_title="ElectroMag Lab", page_icon="🧲", layout="wide")

st.markdown("""
<style>
.main .block-container {padding-top: 1.5rem; max-width: 1450px;}
.hero {padding: 1.2rem 1.5rem; border-radius: 14px; background: linear-gradient(110deg,#15395b,#286a8d); color: white; margin-bottom: 1rem;}
.hero h1 {margin:0; font-size:2rem;} .hero p {margin:.35rem 0 0 0; opacity:.9;}
.metric-note {font-size:.82rem;color:gray;}
</style>
<div class="hero">
<h1>🧲 ElectroMag Lab</h1>
<p>Simulador interactivo de fundamentos de electromagnetismo · SI</p>
</div>
""", unsafe_allow_html=True)

st.sidebar.title("Panel de navegación")
module = st.sidebar.radio(
    "Selecciona un laboratorio",
    ["Inicio", "Campo magnético", "Fuerza de Lorentz", "Ley de Biot–Savart", "Laboratorio comparativo"],
)
st.sidebar.markdown("---")
st.sidebar.caption("Modelo magnetostático en vacío, salvo indicación contraria.")
st.sidebar.caption("Constante: μ₀ = 4π × 10⁻⁷ H/m")

def fmt_tesla(x):
    ax = abs(x)
    if ax >= 1: return f"{x:.5g} T"
    if ax >= 1e-3: return f"{x*1e3:.5g} mT"
    if ax >= 1e-6: return f"{x*1e6:.5g} µT"
    return f"{x:.5g} T"

def metric_row(items):
    cols = st.columns(len(items))
    for col, (label, value) in zip(cols, items):
        col.metric(label, value)

def field_wire(I, r):
    return MU0 * I / (2*np.pi*r)

def field_loop_center(N, I, R):
    return MU0*N*I/(2*R)

def field_loop_axis(N, I, R, z):
    return MU0*N*I*R**2/(2*(R**2+z**2)**1.5)

def make_wire_field_plot(I, extent, resolution=31):
    x = np.linspace(-extent, extent, resolution)
    y = np.linspace(-extent, extent, resolution)
    X, Y = np.meshgrid(x, y)
    R2 = X**2 + Y**2
    R2[R2 < (extent/resolution*0.6)**2] = np.nan
    # Infinite wire along z: B = μ0 I / (2πr), azimuthal direction
    Bx = -MU0*I*Y/(2*np.pi*R2)
    By = MU0*I*X/(2*np.pi*R2)
    fig, ax = plt.subplots(figsize=(7, 5))
    speed = np.sqrt(Bx**2+By**2)
    Bx = np.ma.masked_invalid(Bx)
    By = np.ma.masked_invalid(By)
    speed = np.ma.masked_invalid(speed)
    ax.streamplot(X, Y, Bx, By, color=speed, cmap="viridis", density=1.35, linewidth=1.2, arrowsize=1.1)
    ax.scatter([0], [0], color="crimson", s=100, edgecolor="black", zorder=5)
    ax.text(0.04*extent, 0.04*extent, "I ⊙" if I >= 0 else "I ⊗", color="crimson", weight="bold")
    ax.set(xlabel="x (m)", ylabel="y (m)", title="Líneas de campo alrededor de un conductor rectilíneo")
    ax.set_aspect("equal")
    ax.grid(alpha=.2)
    fig.tight_layout()
    return fig

def make_loop_axis_plot(N, I, R):
    z = np.linspace(-4*R, 4*R, 300)
    B = field_loop_axis(N, I, R, z)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(z, B*1e3, lw=2.5)
    ax.axvline(0, color="gray", ls="--", lw=1)
    ax.scatter([0], [field_loop_center(N,I,R)*1e3], color="crimson", zorder=4)
    ax.set(xlabel="Distancia axial z (m)", ylabel="B (mT)", title="Campo magnético sobre el eje de la espira")
    ax.grid(alpha=.25)
    fig.tight_layout()
    return fig

def biot_savart_polyline(points, current, obs):
    """Campo B en puntos obs por una trayectoria discretizada en segmentos rectos."""
    dl = np.diff(points, axis=0)
    mid = (points[:-1] + points[1:]) / 2
    B = np.zeros((len(obs), 3), dtype=float)
    for dli, ri in zip(dl, mid):
        R = obs - ri
        rnorm = np.linalg.norm(R, axis=1)
        valid = rnorm > 1e-12
        cross = np.cross(np.broadcast_to(dli, R.shape), R)
        B[valid] += (MU0*current/(4*np.pi)) * cross[valid] / (rnorm[valid,None]**3)
    return B

def circular_wire_points(radius, n=500, z0=0):
    t = np.linspace(0, 2*np.pi, n+1)
    return np.column_stack([radius*np.cos(t), radius*np.sin(t), np.full_like(t,z0)])

if module == "Inicio":
    st.subheader("Panel principal")
    st.write("Explora las relaciones entre corriente eléctrica, campo magnético y movimiento de cargas. Los resultados se calculan con las ecuaciones físicas indicadas en cada módulo.")
    metric_row([
        ("Módulos disponibles", "4 laboratorios"),
        ("Sistema de unidades", "SI"),
        ("Modelo principal", "Magnetostática"),
        ("Visualización", "2D / 3D"),
    ])
    st.markdown("### ¿Qué puedes comprobar?")
    c1,c2,c3 = st.columns(3)
    c1.info("**Campo magnético**\n\nCómo cambia B al modificar la corriente o la distancia al conductor.")
    c2.info("**Fuerza de Lorentz**\n\nCómo el campo desvía una partícula cargada y determina el radio de giro.")
    c3.info("**Biot–Savart**\n\nCómo se suman las contribuciones de pequeños segmentos de corriente.")
    st.markdown("### Ruta recomendada para la exposición")
    st.write("1. Comienza con el conductor rectilíneo y la regla de la mano derecha.")
    st.write("2. Cambia a la espira y al solenoide para comparar geometrías.")
    st.write("3. Muestra la trayectoria de una partícula en un campo uniforme.")
    st.write("4. Cierra con la integración numérica de Biot–Savart y su comparación analítica.")
    st.warning("Alcance: esta versión modela corrientes estacionarias y campos prescritos. No representa todavía materiales ferromagnéticos no lineales, histéresis ni propagación de ondas electromagnéticas.")

elif module == "Campo magnético":
    st.subheader("1. Campo magnético producido por corrientes")
    kind = st.selectbox("Configuración", ["Conductor rectilíneo largo", "Espira circular", "Solenoide largo"])
    if kind == "Conductor rectilíneo largo":
        a,b = st.columns([1,1.35])
        with a:
            I = st.slider("Corriente I (A)", 0.1, 100.0, 10.0, 0.1)
            r = st.slider("Distancia radial r (m)", 0.005, 0.50, 0.05, 0.005)
            extent = st.slider("Extensión del plano (m)", 0.1, 1.0, 0.25, 0.05)
            B = field_wire(I,r)
            st.latex(r"B=\\frac{\\mu_0 I}{2\\pi r}")
            metric_row([("Campo B",fmt_tesla(B)),("Corriente",f"{I:.2f} A")])
            st.caption("Supuesto: conductor rectilíneo infinitamente largo, en vacío.")
        with b:
            st.pyplot(make_wire_field_plot(I,extent), use_container_width=True)
        st.markdown("**Comprobación de proporcionalidad**")
        rr = np.linspace(0.01,0.5,200)
        fig,ax = plt.subplots(figsize=(7,3.5))
        ax.plot(rr, field_wire(I,rr)*1e6, lw=2)
        ax.scatter([r],[B*1e6],color="crimson",zorder=3)
        ax.set(xlabel="Distancia r (m)",ylabel="B (µT)",title="Disminución del campo con la distancia")
        ax.grid(alpha=.25); fig.tight_layout(); st.pyplot(fig)
    elif kind == "Espira circular":
        c1,c2 = st.columns([1,1.3])
        with c1:
            I = st.slider("Corriente I (A)",0.1,20.0,0.5,0.1)
            R = st.slider("Radio R (m)",0.01,0.30,0.05,0.005)
            N = st.number_input("Número de espiras N",1,1000,100,1)
            z = st.slider("Posición axial z (m)",-0.5,0.5,0.0,0.005)
            B0 = field_loop_center(N,I,R)
            Bz = field_loop_axis(N,I,R,z)
            st.latex(r"B(z)=\\frac{\\mu_0NIR^2}{2(R^2+z^2)^{3/2}}")
            metric_row([("Campo en el centro",fmt_tesla(B0)),("Campo en z",fmt_tesla(Bz))])
            st.caption("La expresión corresponde a N espiras circulares idénticas y coaxiales.")
        with c2:
            st.pyplot(make_loop_axis_plot(N,I,R), use_container_width=True)
        st.markdown("**Verificación del ejemplo del informe**")
        example = field_loop_center(100,0.5,0.05)
        st.success(f"Para N = 100, I = 0.5 A y R = 0.05 m: B = {example:.6e} T = {example*1e3:.4f} mT.")
    else:
        c1,c2 = st.columns([1,1.3])
        with c1:
            I = st.slider("Corriente I (A)",0.1,20.0,2.0,0.1)
            N = st.number_input("Número de espiras N",1,5000,500,10)
            L = st.slider("Longitud del solenoide L (m)",0.05,2.0,0.5,0.05)
            mur = st.number_input("Permeabilidad relativa μr (modelo lineal)",min_value=0.1,max_value=1000.0,value=1.0,step=0.5)
            nturns = N/L
            B = MU0*mur*nturns*I
            st.latex(r"B\\approx\\mu_0\\mu_r\\frac{N}{L}I")
            metric_row([("Campo ideal interior",fmt_tesla(B)),("Densidad de espiras",f"{nturns:.1f} espiras/m")])
            st.caption("Aproximación de solenoide largo; ignora efectos de borde y saturación.")
        with c2:
            z = np.linspace(-L,L,300)
            profile = B*(0.5+0.5*np.tanh((L/2-np.abs(z))/(0.06*L)))
            fig,ax=plt.subplots(figsize=(7,4))
            ax.plot(z,profile*1e3,lw=2.5)
            ax.axvspan(-L/2,L/2,alpha=.10,label="Zona interior aproximada")
            ax.set(xlabel="Posición axial z (m)",ylabel="B (mT)",title="Perfil ilustrativo del campo axial")
            ax.grid(alpha=.25); ax.legend(); fig.tight_layout(); st.pyplot(fig)
            st.caption("El perfil dibujado es ilustrativo; el valor analítico reportado corresponde al modelo ideal de solenoide largo.")

elif module == "Fuerza de Lorentz":
    st.subheader("2. Fuerza de Lorentz y trayectoria de una partícula")
    st.write("Se integra numéricamente la ecuación de movimiento bajo un campo magnético uniforme y sin campo eléctrico.")
    c1,c2 = st.columns([1,1.4])
    with c1:
        particle = st.selectbox("Partícula de referencia",["Electrón","Protón","Personalizada"])
        if particle == "Electrón":
            q0,m0 = -E_CHARGE,M_ELECTRON
        elif particle == "Protón":
            q0,m0 = E_CHARGE,1.67262192369e-27
        else:
            q0,m0 = E_CHARGE,1.67262192369e-27
        q_scale = st.number_input("Carga q (C)",value=float(q0),format="%.4e") if particle=="Personalizada" else q0
        m = st.number_input("Masa m (kg)",value=float(m0),format="%.4e",min_value=1e-35) if particle=="Personalizada" else m0
        speed = st.number_input("Rapidez inicial (m/s)",value=1.0e6,min_value=1.0,format="%.3e")
        Bval = st.number_input("Campo magnético B (T)",value=0.01,min_value=1e-9,format="%.4e")
        angle = st.slider("Ángulo entre v y B (grados)",0,180,90,1)
        duration_factor = st.slider("Cantidad de períodos simulados",0.25,5.0,2.0,0.25)
        q = q_scale
        theta=np.deg2rad(angle)
        v0=np.array([speed*np.sin(theta),0.0,speed*np.cos(theta)])
        Bvec=np.array([0.0,0.0,Bval])
        vperp=speed*np.sin(theta)
        omega=abs(q)*Bval/m
        period=2*np.pi/omega if omega>0 else 1.0
        t_end=duration_factor*period
        F0=abs(q)*speed*Bval*np.sin(theta)
        radius=m*vperp/(abs(q)*Bval) if abs(q)*Bval>0 else np.inf
        st.latex(r"\\vec F=q(\\vec v\\times\\vec B)")
        metric_row([("Fuerza inicial",f"{F0:.4e} N"),("Radio teórico",f"{radius:.4e} m")])
        st.caption("La fuerza magnética es perpendicular a la velocidad; en este modelo no cambia la energía cinética.")
    with c2:
        def rhs(t,y):
            pos=y[:3]; vel=y[3:]
            acc=(q/m)*np.cross(vel,Bvec)
            return np.concatenate([vel,acc])
        y0=np.concatenate([np.zeros(3),v0])
        sol=solve_ivp(rhs,(0,t_end),y0,rtol=1e-8,atol=1e-10,max_step=t_end/1500)
        pos=sol.y[:3]
        fig=go.Figure()
        fig.add_trace(go.Scatter3d(x=pos[0],y=pos[1],z=pos[2],mode="lines",name="Trayectoria",line=dict(width=5)))
        fig.add_trace(go.Scatter3d(x=[0],y=[0],z=[0],mode="markers",name="Inicio",marker=dict(size=5,color="red")))
        fig.update_layout(title="Trayectoria tridimensional de la partícula",scene=dict(xaxis_title="x (m)",yaxis_title="y (m)",zaxis_title="z (m)",aspectmode="data"),height=550,margin=dict(l=0,r=0,t=45,b=0))
        st.plotly_chart(fig,use_container_width=True)
        speed_num=np.linalg.norm(sol.y[3:],axis=0)
        st.caption(f"Rapidez inicial: {speed_num[0]:.6e} m/s · Rapidez final: {speed_num[-1]:.6e} m/s · Variación relativa: {abs(speed_num[-1]-speed_num[0])/speed_num[0]:.3e}")
    st.info("Para θ = 90° se obtiene movimiento circular; para θ = 0° o 180° la fuerza magnética es nula; para otros ángulos se obtiene una hélice.")

elif module == "Ley de Biot–Savart":
    st.subheader("3. Ley de Biot–Savart: integración numérica")
    st.write("Se discretiza un conductor en pequeños segmentos y se suman sus contribuciones vectoriales al campo magnético.")
    c1,c2=st.columns([1,1.35])
    with c1:
        geometry=st.selectbox("Geometría de corriente",["Espira circular","Dos espiras coaxiales"])
        I=st.slider("Corriente por espira (A)",0.1,20.0,1.0,0.1)
        R=st.slider("Radio de cada espira (m)",0.01,0.30,0.05,0.005)
        Nseg=st.select_slider("Segmentos de discretización",options=[40,80,160,320,640],value=320)
        if geometry=="Dos espiras coaxiales":
            separation=st.slider("Separación entre espiras (m)",0.01,0.50,0.10,0.01)
        else:
            separation=0.0
        zobs=st.slider("Punto de observación z (m)",-0.5,0.5,0.0,0.005)
        obs=np.array([[0.0,0.0,zobs]])
        loops=[circular_wire_points(R,Nseg,0.0)]
        if geometry=="Dos espiras coaxiales":
            loops.append(circular_wire_points(R,Nseg,separation))
        Bvec=np.zeros(3)
        for pts in loops:
            Bvec += biot_savart_polyline(pts,I,obs)[0]
        Bnum=np.linalg.norm(Bvec)
        Banalytic=(field_loop_axis(1,I,R,zobs) + field_loop_axis(1,I,R,zobs-separation)) if geometry=="Dos espiras coaxiales" else field_loop_axis(1,I,R,zobs)
        error=abs(Bnum-Banalytic)/abs(Banalytic)*100 if Banalytic else 0
        st.latex(r"d\\vec B=\\frac{\\mu_0 I}{4\\pi}\\frac{d\\vec l\\times\\hat r}{r^2}")
        metric_row([("Campo numérico",fmt_tesla(Bnum)),("Campo analítico",fmt_tesla(Banalytic))])
        st.metric("Diferencia relativa",f"{error:.5f} %")
        st.caption("En dos espiras, el campo analítico se evalúa sobre el eje común, sumando ambos aportes.")
    with c2:
        zgrid=np.linspace(-0.5,0.5,300)
        Bgrid=[]
        for zz in zgrid:
            total=0.0
            for pts in loops:
                total+=biot_savart_polyline(pts,I,np.array([[0.0,0.0,zz]]))[0,2]
            Bgrid.append(total)
        fig,ax=plt.subplots(figsize=(7,4))
        ax.plot(zgrid,np.array(Bgrid)*1e3,lw=2,label="Biot–Savart numérico")
        ax.axvline(zobs,color="gray",ls="--",label="Punto seleccionado")
        ax.scatter([zobs],[Bnum*1e3],color="crimson",zorder=4)
        ax.set(xlabel="Posición axial z (m)",ylabel="Componente Bz (mT)",title="Campo calculado sobre el eje")
        ax.grid(alpha=.25);ax.legend();fig.tight_layout();st.pyplot(fig)
        st.caption(f"Componentes en el punto: Bx = {Bvec[0]:.3e} T · By = {Bvec[1]:.3e} T · Bz = {Bvec[2]:.3e} T")
    st.markdown("**Interpretación:** al aumentar el número de segmentos, la aproximación discreta converge al resultado de la integral para esta geometría.")

elif module == "Laboratorio comparativo":
    st.subheader("4. Laboratorio de relaciones físicas")
    experiment=st.selectbox("Experimento",["Campo de hilo: B frente a I y r","Espira: B frente a N e I","Lorentz: fuerza frente al ángulo"])
    if experiment=="Campo de hilo: B frente a I y r":
        I=st.slider("Corriente fija I (A)",1.0,100.0,10.0,1.0)
        r=np.linspace(.01,.5,250)
        fig,ax=plt.subplots(figsize=(8,4))
        for current in [I/2,I,2*I]:
            ax.plot(r,field_wire(current,r)*1e6,label=f"I = {current:g} A")
        ax.set(xlabel="Distancia r (m)",ylabel="B (µT)",title="Dependencia B = μ₀I/(2πr)")
        ax.grid(alpha=.25);ax.legend();fig.tight_layout();st.pyplot(fig)
        st.write("Conclusión esperada: B aumenta linealmente con I y disminuye inversamente con r.")
    elif experiment=="Espira: B frente a N e I":
        R=st.slider("Radio R (m)",.01,.2,.05,.005)
        currents=[.5,1,2,3]
        Ns=np.arange(10,210,10)
        fig,ax=plt.subplots(figsize=(8,4))
        for cur in currents:
            ax.plot(Ns,[field_loop_center(int(n),cur,R)*1e3 for n in Ns],label=f"I = {cur:g} A")
        ax.set(xlabel="Número de espiras N",ylabel="B central (mT)",title="B = μ₀NI/(2R)")
        ax.grid(alpha=.25);ax.legend();fig.tight_layout();st.pyplot(fig)
        st.write("Conclusión esperada: para una geometría fija, el campo central es proporcional a N e I.")
    else:
        q=st.number_input("Carga |q| (C)",value=E_CHARGE,format="%.4e")
        v=st.number_input("Rapidez v (m/s)",value=1e6,format="%.4e")
        B=st.number_input("Campo B (T)",value=.01,format="%.4e")
        ang=np.linspace(0,180,361)
        F=abs(q)*v*B*np.sin(np.deg2rad(ang))
        fig,ax=plt.subplots(figsize=(8,4))
        ax.plot(ang,F,lw=2.5)
        ax.set(xlabel="Ángulo entre v y B (grados)",ylabel="Fuerza magnética (N)",title="F = |q|vB sen(θ)")
        ax.grid(alpha=.25);fig.tight_layout();st.pyplot(fig)
        st.write("Conclusión esperada: la fuerza es nula para movimiento paralelo y máxima para movimiento perpendicular.")

st.markdown("---")
st.caption("ElectroMag Lab · Herramienta didáctica de cálculo y visualización. Resultados sujetos a los supuestos físicos indicados en cada módulo.")
