import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import math
import matplotlib.dates as mdates

# Eficiencia del ciclo (según Wang et al.)
ETA_CICLO = 0.40  # por ejemplo, la eficiencia elegida


def cargar_tmy(ruta_csv):
    """
    Lee el archivo TMY descargado del Explorador Solar.
    """
    df = pd.read_csv(ruta_csv, skiprows=41, sep=',')

    # Convertir texto a fecha-hora para poder filtrar por día/hora
    df['Fecha/Hora'] = pd.to_datetime(df['Fecha/Hora'])

    return df


def eficiencia_colector(dni, t_amb, T_in=239):
    """
    Calcula la eficiencia instantánea del colector solar.

    Ecuación:
    η = IAM * η0 - 1.5*(ΔT/DNI) - 0.0016*(ΔT**2 / DNI)
    Donde:
    - IAM = 0.99099 (theta = 0° fijo todo el año)
    - η0  = 0.84
    - ΔT  = T_in - t_amb
    """

    IAM = 0.99099
    eta0 = 0.84
    deltaT = T_in - t_amb

    # Evitar división por cero cuando DNI = 0
    if dni <= 0:
        return 0

    eta = IAM * eta0 \
          - 1.5 * (deltaT / dni) \
          - 0.0016 * ((deltaT**2) / dni)

    # La eficiencia no puede ser negativa
    return max(eta, 0)

def diseno_campo_solar_SM1(ETA_CICLO = 0.40):
    
    # 1) Calor requerido por el ciclo (Q_PC)
    W_net = 100e6              # 100 MW en W
    Q_PC = W_net / ETA_CICLO   # [W]

    # 2) Condiciones de diseño del campo solar
    DNI_diseno = 1040.0        # W/m2 (Tabla 1)
    T_amb_diseno = 19.5        # °C (Tabla 1)

    # Eficiencia del colector en condiciones de diseño
    eta_diseno = eficiencia_colector(DNI_diseno, T_amb_diseno)

    # 3) Parámetros del loop (Tabla 2)
    A_loop = 574.77            # m2, superficie activa por loop

    # Calor útil por loop en diseño
    Q_loop = eta_diseno * DNI_diseno * A_loop   # [W]

    # 4) Número de loops necesarios (redondeo hacia arriba)
    n_loops = math.ceil(Q_PC / Q_loop)

    # 5) Área total del campo solar
    A_campo = n_loops * A_loop

    print("\n=== Diseño campo solar para SM = 1 ===")
    print(f"Eficiencia del ciclo (ETA_CICLO)      = {ETA_CICLO:.3f}")
    print(f"Calor requerido por el ciclo Q_PC     = {Q_PC/1e6:.2f} MW")
    print(f"Eficiencia colector (cond. diseño)    = {eta_diseno:.3f}")
    print(f"Calor por loop Q_loop                 = {Q_loop/1e6:.3f} MW")
    print(f"Número de loops necesarios (entero)   = {n_loops}")
    print(f"Área total del campo solar A_campo    = {A_campo:.1f} m2")

    return n_loops, A_campo, Q_PC

def factor_capacidad(potencias_MW, W_nominal=100.0):
    """
    Calcula el factor de capacidad anual.
    - potencias_MW: serie o array con la potencia neta horaria [MW]
    - W_nominal: potencia nominal del ciclo [MW] (aquí 100 MW)
    """
    horas_anio = len(potencias_MW)          # número de horas del TMY
    energia_total_MWh = potencias_MW.sum()  # suma de MW*h = MWh

    FC = energia_total_MWh / (W_nominal * horas_anio)
    return FC


def potencia_horaria_sin_TES(df_tmy, A_campo, ETA_CICLO = 0.40):
    """
    Calcula la potencia térmica del campo solar y la potencia neta del ciclo
    para cada hora del año TMY (ítem 3.2.2), SIN almacenamiento térmico.
    """
    pot_termica = []    # [W]
    pot_electrica = []  # [W]

    for _, fila in df_tmy.iterrows():
        dni = fila['dni']
        t_amb = fila['temp']

        eta = eficiencia_colector(dni, t_amb)
        Q_solar_h = eta * dni * A_campo       # [W]
        W_net_h = ETA_CICLO * Q_solar_h       # [W]

        pot_termica.append(Q_solar_h)
        pot_electrica.append(W_net_h)

    resultados = pd.DataFrame({
        'Fecha/Hora': df_tmy['Fecha/Hora'],
        'Q_solar_W': pot_termica,
        'W_neta_W': pot_electrica
    })

    resultados['Q_solar_MW'] = resultados['Q_solar_W'] / 1e6
    resultados['W_neta_MW'] = resultados['W_neta_W'] / 1e6

    return resultados

def simular_anio_con_TES(resultados_base, SM, t_TES_h, W_nominal=100.0, ETA_CICLO=0.40):


    """
    Simula un año completo con TES para un múltiplo solar SM dado.
    - resultados_base: DataFrame con columna 'W_neta_MW' para SM = 1 (potencia potencial)
    - SM: múltiplo solar
    - t_TES_h: tamaño del TES en horas (por ejemplo, 10 h)
    - W_nominal: potencia nominal del ciclo (100 MW)
    - ETA_CICLO: eficiencia del ciclo (0.45)
    
    Devuelve:
    - array con potencia neta horaria efectiva [MW] (limitada por el TES y W_nominal)
    """
    # Potencia de referencia del ciclo (eléctrica) [MW]
    Qdot_PC = W_nominal    # antes estaba W_nominal / ETA_CICLO

    # Potencia térmica del campo para SM=1 (desde resultados_base)
    W_pot_SM1 = resultados_base['W_neta_MW'].values
    Qdot_SF_SM1 = W_pot_SM1 / ETA_CICLO   # [MW_th]

    # Escalar por SM
    Qdot_SF = SM * Qdot_SF_SM1            # [MW_th] para este SM

    # Capacidad máxima del TES (MWh_th)
    Qmax_TES = t_TES_h * Qdot_PC

    Q_TES = 0.0
    W_net_efectiva = []

    for q_sf in Qdot_SF:
        if q_sf >= Qdot_PC:
            # Sobra solar → ciclo a 100 MW, cargamos TES
            excedente = q_sf - Qdot_PC
            Q_TES = min(Q_TES + excedente, Qmax_TES)
            W_net = W_nominal
        else:
            # Falta solar → usamos TES si hay
            deficit = Qdot_PC - q_sf
            if Q_TES >= deficit:
                Q_TES -= deficit
                W_net = W_nominal
            else:
                q_util = q_sf + Q_TES
                W_net = q_util * ETA_CICLO
                Q_TES = 0.0

        W_net_efectiva.append(W_net)

    return np.array(W_net_efectiva)


if __name__ == "__main__":
    # 1) Cargar TMY
    
    df_tmy = cargar_tmy("Crucero_TMY.csv")

    # 2) Diseño campo solar para SM = 1 (3.2.1)
    n_loops, A_campo, Q_PC = diseno_campo_solar_SM1(ETA_CICLO = 0.40)

    # 3) Potencia horaria para TODO el año (3.2.2)
    resultados = potencia_horaria_sin_TES(df_tmy, A_campo, ETA_CICLO = 0.40)

    # === Factor de capacidad base (3.4, caso SM = 1, sin TES) ===
    FC_base = factor_capacidad(resultados['W_neta_MW'], W_nominal=100.0)
    print(f"Factor de capacidad base (SM=1, sin TES): {FC_base:.3f}")


    # Fecha “ficticia” con mismo mes/día/hora pero año fijo (2000)
    resultados['Fecha_TMY'] = resultados['Fecha/Hora'].apply(
    lambda d: d.replace(year=2000)
    )

# ========= 3.2.2 Mapa de potencia generada por hora (año TMY) =========
# Queremos: eje X = días del año (marcados por meses),
#           eje Y = hora del día (0–23),
#           colores = potencia neta [MW].

df_plot = resultados.copy()
df_plot['dia_ano'] = df_plot['Fecha/Hora'].dt.dayofyear   # 1..365
df_plot['hora']    = df_plot['Fecha/Hora'].dt.hour        # 0..23

# Matriz 24 x 365 (horas x días). Si hay varias entradas en la misma hora/día,
# se promedia la potencia.
pivot = df_plot.pivot_table(
    index='hora',
    columns='dia_ano',
    values='W_neta_MW',
    aggfunc='mean'
)

pivot = pivot.reindex(index=range(0, 24), columns=range(1, 366))
pivot = pivot.fillna(0.0)

# Posición del primer día de cada mes para marcar en el eje X
mes_inicio = (
    df_plot
    .groupby(df_plot['Fecha/Hora'].dt.month)['dia_ano']
    .min()
    .sort_index()
)

ticks_x   = mes_inicio.values
labels_x  = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
             'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

plt.figure(figsize=(12, 4))
# extent para que el eje X vaya de 1 a 365 y el Y de 0 a 24
im = plt.imshow(
    pivot.values,
    aspect='auto',
    origin='lower',
    cmap='viridis',
    extent=[1, 365, 0, 24]
)

plt.xticks(ticks_x, labels_x)
plt.yticks(range(0, 25, 2))

plt.xlabel('Mes del año')
plt.ylabel('Hora del día')
plt.title('Potencia neta horaria del ciclo térmico (año TMY)')

cbar = plt.colorbar(im)
cbar.set_label('Potencia neta [MW]')

plt.tight_layout()
plt.show()


    
    # Buscar el día con mayor radiación directa normal (DNI) acumulada en el año
df_tmy['dia'] = df_tmy['Fecha/Hora'].dt.date
dni_diario = df_tmy.groupby('dia')['dni'].sum()
dia_max_DNI = dni_diario.idxmax()

dia_max_DNI = dni_diario.idxmax()

# Número de día dentro del año
dia_ano = dia_max_DNI.timetuple().tm_yday

# DNI total ese día
dni_total_dia = dni_diario[dia_max_DNI]

print(f"Día con mayor radiación del año: {dia_max_DNI} (día {dia_ano}) → {dni_total_dia:.2f} W/m²·día")



dia_representativo = dia_max_DNI
mask = resultados['Fecha/Hora'].dt.date == dia_representativo
datos_dia = resultados[mask]



   # ================= 3.2.3: Área real vs múltiplo solar (SM) =================
    # Según ecuación (6) del enunciado: SM = Ar / An  →  Ar = SM * An
    # Aquí usamos A_campo (SM = 1) como área nominal An.

A_nominal = A_campo                      # [m2] área para SM = 1
SM_vals = np.linspace(1, 4, 20)          # SM desde 1 a 4, con 20 valores
A_real_vals = SM_vals * A_nominal        # [m2] área real para cada SM

plt.figure()
plt.plot(SM_vals, A_real_vals / 1e4, label="Área real (malla)")
plt.scatter(SM_vals, A_real_vals / 1e4, color='red', s=25, label="Puntos calculados")
plt.xlabel("Múltiplo solar SM [-]")
plt.ylabel("Área real del campo solar [ha]")
plt.title("Área real del campo solar vs múltiplo solar (SM)")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# ============== 3.3.1: Inventario de TES en un día soleado =================
# Parámetros del ciclo (coherentes con lo usado antes)
W_net_diseno = 100.0      # [MW] potencia neta de diseño
ETA_CICLO    = 0.40       # eficiencia del ciclo (según Wang et al.)
Qdot_PC      = W_net_diseno / ETA_CICLO   # [MW_th] calor requerido por el ciclo

# Usamos como día "soleado" el día de mayor DNI que ya calculamos (dia_max_DNI)
dia_TES = dia_max_DNI
mask_TES = resultados['Fecha/Hora'].dt.date == dia_TES
datos_dia_TES = resultados[mask_TES].copy()

# Potencia térmica del campo solar ese día [MW_th]
# (recordando que Q_solar_MW es la potencia térmica del campo solar)
Qdot_SF = datos_dia_TES['Q_solar_MW']     # [MW_th]

# Vector de horas del día (para el gráfico)
horas = datos_dia_TES['Fecha/Hora'].dt.hour.values


def inventario_TES(Qdot_SF, Qdot_PC, t_TES_h):
    """
    Calcula el inventario horario del TES para un tamaño dado t_TES_h [h].
    Qdot_SF y Qdot_PC en MW_th -> inventario en MWh_th.
    """
    # Capacidad máxima del TES [MWh_th]
    Q_max = t_TES_h * Qdot_PC

    inventario = []
    Q_TES = 0.0      # inventario inicial [MWh_th]

    for q_sf in Qdot_SF:
        # Energía disponible/deficitaria en esta hora (en MW_th)
        excedente = max(q_sf - Qdot_PC, 0.0)   # carga (ecuación 7)
        deficit   = max(Qdot_PC - q_sf, 0.0)   # descarga (ecuación 8)

        if excedente > 0:
            # Fase de carga
            Q_TES = min(Q_TES + excedente, Q_max)
        elif deficit > 0:
            # Fase de descarga
            descarga = min(Q_TES, deficit)
            Q_TES -= descarga
            # Si no hay TES disponible, Q_TES se queda en 0

        inventario.append(Q_TES)

    return np.array(inventario), Q_max


# Inventario para TES de 8 h y 18 h
invent_8h,  Qmax_8h  = inventario_TES(Qdot_SF, Qdot_PC, t_TES_h=8.0)
invent_18h, Qmax_18h = inventario_TES(Qdot_SF, Qdot_PC, t_TES_h=18.0)

# Gráfico del inventario de calor almacenado durante el día
plt.figure(figsize=(10, 5))
plt.plot(horas, invent_8h,  label="TES 8 h")
plt.plot(horas, invent_18h, label="TES 18 h")
plt.xlabel("Hora del día")
plt.ylabel("Inventario TES [MWh térmicos]")
plt.title(f"Inventario de calor en TES - día soleado ({dia_TES})")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# ====== Gráfico adicional 3.3.1: Inventario TES para SM = 2.5 ======
SM_graf = 2.5

# Escalar el campo solar del día soleado para SM = 2.5
Qdot_SF_SM = SM_graf * Qdot_SF   # [MW_th] para este SM

# Inventario para TES de 8 y 18 h con SM = 2.5
invent_8h_SM, Qmax_8h_SM   = inventario_TES(Qdot_SF_SM, Qdot_PC, t_TES_h=8.0)
invent_18h_SM, Qmax_18h_SM = inventario_TES(Qdot_SF_SM, Qdot_PC, t_TES_h=18.0)

# Gráfico del inventario de calor almacenado durante el día (SM = 2.5)
plt.figure(figsize=(10, 5))
plt.plot(horas, invent_8h_SM,  label=f"TES 8 h (SM = {SM_graf})")
plt.plot(horas, invent_18h_SM, label=f"TES 18 h (SM = {SM_graf})")
plt.xlabel("Hora del día")
plt.ylabel("Inventario TES [MWh térmicos]")
plt.title(f"Inventario de calor en TES - día soleado {dia_TES} (SM = {SM_graf})")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()




   # ============== 3.4.1: Factor de capacidad vs SM (TES = 10 h) ==============
t_TES_10h = 10.0                          # [h] tamaño del TES
SM_vals = np.linspace(1.0, 4.0, 20)       # SM entre 1 y 4 (20 valores)

FC_con_TES = []

for sm in SM_vals:
    # Simulamos el año con TES para cada SM
    W_series = simular_anio_con_TES(
        resultados_base=resultados,
        SM=sm,
        t_TES_h=t_TES_10h,
        W_nominal=100.0,
        ETA_CICLO=ETA_CICLO      # usamos la eficiencia global del Wang
    )

    # Factor de capacidad del sistema completo
    FC = factor_capacidad(W_series, W_nominal=100.0)
    FC_con_TES.append(FC)

FC_con_TES = np.array(FC_con_TES)

print("\n=== 3.4.1 Factor de capacidad con TES de 10 h ===")
for sm, fc in zip(SM_vals[::5], FC_con_TES[::5]):   # muestra 4 puntos aprox
    print(f"SM = {sm: .2f} -> FC = {fc: .3f}")

plt.figure()
plt.plot(SM_vals, FC_con_TES, marker='o')
plt.xlabel("Múltiplo solar SM [-]")
plt.ylabel("Factor de capacidad del sistema completo [-]")
plt.title("Factor de capacidad vs SM (TES = 10 h)")
plt.grid(True)
plt.tight_layout()
plt.show()

   # ============== 3.4.2: Mapa de calor FC(SM, TES) ==============
SM_vals_2D = np.linspace(1.0, 4.0, 20)            # eje x: SM entre 1 y 4
TES_vals  = np.array([5.0, 10.0, 15.0, 20.0])     # eje y: 4 valores de TES [h]

# Matriz de factores de capacidad: filas = TES, columnas = SM
FC_grid = np.zeros((len(TES_vals), len(SM_vals_2D)))

for i, t_h in enumerate(TES_vals):
    for j, sm in enumerate(SM_vals_2D):
        W_series = simular_anio_con_TES(
            resultados_base=resultados,
            SM=sm,
            t_TES_h=t_h,
            W_nominal=100.0,
            ETA_CICLO=ETA_CICLO
        )
        FC_grid[i, j] = factor_capacidad(W_series, W_nominal=100.0)

# (Opcional) imprimir algunos valores promedio para revisar
print("\n=== 3.4.2 Factor de capacidad (SM vs TES) ===")
for i, t_h in enumerate(TES_vals):
    print(f"TES = {t_h:.0f} h -> FC promedio ≈ {FC_grid[i, :].mean():.3f}")

# Mapa de calor / curvas de nivel
SM_mesh, TES_mesh = np.meshgrid(SM_vals_2D, TES_vals)

plt.figure(figsize=(8, 5))
cont = plt.contourf(SM_mesh, TES_mesh, FC_grid, levels=20)
cbar = plt.colorbar(cont)
cbar.set_label("Factor de capacidad [-]")

plt.xlabel("Múltiplo solar SM [-]")
plt.ylabel("Almacenamiento térmico TES [h]")
plt.title("3.4.2 Factor de capacidad del sistema (SM vs TES)")
plt.grid(False)
plt.tight_layout()
plt.show()

# === 3.4.3 Costo del sistema (SM vs TES) ==========================
SM_values       = np.linspace(1.0, 4.0, 20)        # eje x (SM)
tes_hours_values = np.array([5, 10, 15, 20])       # eje "curvas de nivel" (TES en h)

# --- Parámetros de costo (del enunciado) ---
costo_m2_campo = 170.0   # USD/m2, costo del campo solar
costo_m3_TES   = 700.0   # USD/m3, costo del TES

# --- Propiedades medias de las sales para calcular el volumen del TES ---
T_hot  = 680.0  # °C
T_cold = 290.0  # °C
T_avg  = 0.5 * (T_hot + T_cold)

rho_salt = 2090.0 - 0.636 * T_avg         # kg/m3
cp_salt  = 1443.0 + 0.172 * T_avg / 3.0   # J/(kg·°C)
deltaT   = T_hot - T_cold                 # °C
cap_vol  = rho_salt * cp_salt * deltaT    # J/m3

# Calor de diseño del ciclo: Q_PC viene de diseno_campo_solar_SM1 en [W]
Q_PC_W  = Q_PC              # [W térmicos]
Q_PC_MW = Q_PC_W / 1e6      # [MW] (opcional, por si quieres imprimir)

# Matriz de costos: filas = TES (5,10,15,20), columnas = SM
cost_matrix = np.zeros((len(tes_hours_values), len(SM_values)))

for i, t_TES_h in enumerate(tes_hours_values):
        for j, SM in enumerate(SM_values):

            # 1) Costo del campo solar (área real escala con SM)
            A_real = A_campo * SM                 # m2 (A_campo es el área para SM=1)
            costo_campo = A_real * costo_m2_campo # USD

            # 2) Costo del TES
            #    Energía que debe almacenar el TES: Q_TES_total = t_TES * Q_PC
            energia_TES_J = Q_PC_W * t_TES_h * 3600.0  # J = W * h * 3600
            V_TES_m3 = energia_TES_J / cap_vol         # m3
            costo_TES = V_TES_m3 * costo_m3_TES        # USD

            # 3) Costo total (en millones de USD)
            costo_total_MUSD = (costo_campo + costo_TES) / 1e6
            cost_matrix[i, j] = costo_total_MUSD

# ===== ÚNICO GRÁFICO DEL 3.4.3 =====
SM_mesh, TES_mesh = np.meshgrid(SM_values, tes_hours_values)

plt.figure(figsize=(8, 5))
cont = plt.contourf(SM_mesh, TES_mesh, cost_matrix, levels=20)
cbar = plt.colorbar(cont)
cbar.set_label('Costo total [MUSD]')

plt.xlabel('Múltiplo solar SM [-]')
plt.ylabel('Almacenamiento térmico TES [h]')
plt.title('3.4.3 Costo total del sistema (SM vs TES)')
plt.tight_layout()
plt.show()


