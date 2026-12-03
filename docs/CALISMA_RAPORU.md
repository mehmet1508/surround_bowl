# Çalışma Raporu: 3D Bowl Yöntemiyle Surround-View Rekonstrüksiyonu

Bu rapor, `surround_bowl` uygulamasını baştan sona anlamak için bir çalışma
rehberi olarak yazıldı. Her bölüm aynı sırayı izler:

1. **Sezgi:** ne problemi çözüyoruz?
2. **Matematik:** hangi formül, neden?
3. **Kod:** depodaki gerçek koddan alıntılar ve satır linkleri.

Kod alıntılarında docstring'ler kısaltıldı, mantık birebir aynıdır. Satır
linkleri GitHub'da ve VS Code'da tıklanabilir.

---

## İçindekiler

1. [Problem ve genel fikir](#1-problem-ve-genel-fikir)
2. [Uygulamanın genel akışı](#2-uygulamanın-genel-akışı)
3. [Koordinat sistemleri](#3-koordinat-sistemleri)
4. [Fisheye kamera modeli](#4-fisheye-kamera-modeli)
5. [Bowl yüzeyi](#5-bowl-yüzeyi)
6. [Doku eşleme ve LUT](#6-doku-eşleme-ve-lut)
7. [Harmanlama (blending)](#7-harmanlama-blending)
8. [Fotometrik telafi](#8-fotometrik-telafi)
9. [Stitcher: parçaları birleştirmek](#9-stitcher-parçaları-birleştirmek)
10. [3D görüntüleme](#10-3d-görüntüleme)
11. [Değerlendirme ve sonuçlar](#11-değerlendirme-ve-sonuçlar)
12. [Veri setleri nasıl hazırlandı](#12-veri-setleri-nasıl-hazırlandı)
13. [Sınırlamalar ve artefaktlar](#13-sınırlamalar-ve-artefaktlar)
14. [Kodu okuma sırası, sorular ve alıştırmalar](#14-kodu-okuma-sırası-sorular-ve-alıştırmalar)
15. [Sözlük](#15-sözlük)

---

## 1. Problem ve genel fikir

Bir aracın önüne, arkasına ve iki yan aynasına birer **fisheye kamera**
takılı. Fisheye lensler 190° görüş açısına sahiptir; dört kamera birlikte
aracın çevresini tamamen görür. Amaç, bu dört görüntüden aracın çevresini
**tek bir 3D sahne** olarak göstermek. Sürücü sahneyi istediği açıdan
(yukarıdan, arkadan, yandan) izleyebilmeli.

Gerçek bir 3D rekonstrüksiyon, her pikselin derinliğini bilmeyi gerektirir.
Bu pahalı ve hataya açıktır. **Bowl (kase) yöntemi** bunun yerine basit bir
varsayım yapar:

> Dünyadaki her şey, aracı çevreleyen sabit bir **kase yüzeyinin** üzerindedir.
> Kasenin tabanı düz zemin, kenarları yukarı kıvrılan duvarlardır.

Bu varsayım iki bölgede iyi çalışır:

- **Yakın çevrede** çoğu şey gerçekten zemindir: yol, şerit çizgileri,
  kaldırım. Kasenin düz tabanı bunları doğru gösterir.
- **Uzakta** binalar, ağaçlar ve gökyüzü dik duvarlara yansıtılır ve
  "yukarıda" görünür. Sadece düz bir zemin düzlemi kullansaydık (klasik kuş
  bakışı / IPM), uzak nesneler sonsuza doğru uzayıp kaybolurdu.

Bedeli, zemin üzerinde duran yüksek nesnelerin (yakındaki arabalar, direkler)
bozulmasıdır. Bu bozulmayı 13. bölümde göreceğiz.

![Arkadan takip görünümü](figures/view_chase.png)

*Sentetik veri setinde arkadan takip görünümü. Zemin çizgileri kamera
sınırlarında kesintisiz devam ediyor; ortadaki kutu aracın yer tutucu
modeli.*

---

## 2. Uygulamanın genel akışı

Uygulama, işi **iki aşamaya** ayırır. Performansın anahtarı bu ayrımdır.

```mermaid
flowchart LR
    subgraph ONCE["Bir kez (kurulum, ~2 s)"]
        C[Kalibrasyon<br/>camera_model.py] --> B[Bowl yüzeyi<br/>bowl.py]
        B --> L["LUT: texel → piksel<br/>projection_lut.py"]
        L --> W[Harmanlama ağırlıkları<br/>blending.py]
        W --> G[Örtüşme örnekleri<br/>photometric.py]
    end
    subgraph FRAME["Her kare (~120–160 ms)"]
        I[4 kamera görüntüsü] --> R[cv2.remap × 4]
        R --> K[Kazanç tahmini]
        K --> S["Σ wᵢ · gᵢ · Iᵢ"]
        S --> T[Bowl dokusu]
    end
    G -.-> K
    W -.-> S
    L -.-> R
    T --> V[PyVista görüntüleyici<br/>viewer.py]
```

Kamera kalibrasyonu ve bowl geometrisi sabit olduğu için şunlar **bir kez**
hesaplanır: kasenin her noktasının hangi kameranın hangi pikseline
düştüğü (LUT) ve hangi kameranın ne ağırlıkla katkı vereceği. Her karede
geriye sadece "pikselleri tabloya göre kopyala ve topla" işi kalır.
Üretimdeki surround-view sistemleri de böyle çalışır.

**Modül haritası:**

| Modül | Görevi |
|---|---|
| [geometry.py](../surround_bowl/geometry.py) | Koordinat çerçeveleri, dönüş matrisleri |
| [camera_model.py](../surround_bowl/camera_model.py) | Fisheye projeksiyon / ters projeksiyon |
| [dataset.py](../surround_bowl/dataset.py) | Kalibrasyon, maske ve görüntü okuma |
| [config.py](../surround_bowl/config.py) | Tüm parametreler (bowl, blend, doku) |
| [bowl.py](../surround_bowl/bowl.py) | Kase yüzeyi: mesh + yoğun texel ızgarası |
| [projection_lut.py](../surround_bowl/projection_lut.py) | Texel → piksel tabloları |
| [blending.py](../surround_bowl/blending.py) | Kamera ağırlıkları |
| [photometric.py](../surround_bowl/photometric.py) | Pozlama farklarını telafi |
| [stitcher.py](../surround_bowl/stitcher.py) | Hepsini birleştiren orkestratör |
| [viewer.py](../surround_bowl/viewer.py) | Etkileşimli 3D pencere |
| [bev.py](../surround_bowl/bev.py) | Kuş bakışı referans kamerası |
| [evaluate.py](../surround_bowl/evaluate.py) | Sayısal ölçümler |
| [main.py](../surround_bowl/main.py) | Komut satırı giriş noktası |

---

## 3. Koordinat sistemleri

İki koordinat sistemi var. Hataların çoğu bunların karıştırılmasından çıkar.

**Araç (dünya) çerçevesi, ISO 8855:**

- x ileri, y sola, z yukarı.
- Orijin, kamera düzeneğinin merkezinin altında, zemin üzerindedir (z = 0).

**Kamera çerçevesi, OpenCV:**

- x sağa, y aşağı, z optik eksen boyunca (kameranın baktığı yön).

Bir kameranın pozu iki şeyle tanımlanır:

- `rotation` (R): kamera eksenlerini araç eksenlerine çeviren 3×3 matris.
- `position` (t): kamera merkezinin araç çerçevesindeki konumu.

$$p_{araç} = R \cdot p_{kamera} + t \qquad\Longleftrightarrow\qquad p_{kamera} = R^\top (p_{araç} - t)$$

R'nin sütunları çok kullanışlıdır: 1. sütun kameranın "sağ" yönü, 2. sütun
"aşağı" yönü, 3. sütun **optik eksen**, hepsi araç çerçevesinde ifade
edilmiş.

R'yi elle yazmak zordur. Bunun yerine sezgisel montaj açılarından üretiyoruz:

- **yaw:** z ekseni etrafında dönüş. 0° ileri, +90° sol.
- **pitch:** aşağı eğim. Pozitif değer yere bakar.
- **roll:** optik eksen etrafında dönüş.

[geometry.py:70](../surround_bowl/geometry.py#L70):

```python
# Kamera eksenleri (sağ, aşağı, ileri) -> araç eksenleri, yaw=pitch=roll=0 iken.
_CAMERA_BASE_ROTATION = np.array([[0.0, 0.0, 1.0],
                                  [-1.0, 0.0, 0.0],
                                  [0.0, -1.0, 0.0]])

def camera_rotation_from_mount(yaw_deg, pitch_deg, roll_deg=0.0):
    yaw, pitch, roll = np.deg2rad([yaw_deg, pitch_deg, roll_deg])
    return rotation_z(yaw) @ rotation_y(pitch) @ rotation_x(roll) @ _CAMERA_BASE_ROTATION
```

`_CAMERA_BASE_ROTATION`'ın sütunlarını okuyun:

- kamera x'i (sağ) → aracın −y'si (sağ taraf);
- kamera y'si (aşağı) → −z;
- kamera z'si (ileri) → +x.

Sonra sırayla roll, pitch ve yaw uygulanır. Ters işlemi
`mount_angles_from_rotation` ([geometry.py:96](../surround_bowl/geometry.py#L96))
yapar. SynWoodScape kalibrasyon hatasını bulmamızı sağlayan araç buydu
(bölüm 12).

> 💡 **İpucu:** `world_to_camera` fonksiyonu `(p - t) @ R` yazar. Bu,
> satır-vektör gösteriminde $R^\top (p - t)$ ile aynıdır.

---

## 4. Fisheye kamera modeli

### 4.1 Pinhole neden yetmez?

Normal (pinhole) kamerada bir 3D nokta görüntüye şöyle düşer:

$$u = f \cdot \frac{x}{z} + c_x$$

z → 0 iken (görüş açısı 90°'ye yaklaşırken) bu ifade sonsuza gider; pinhole
modeli 180°'nin üzerini hiç gösteremez. Fisheye lensler ise **açıyı**
yarıçapa çevirir. Fisheye modellerinin hepsi aynı iskeleti paylaşır:

1. Işının optik eksenle yaptığı **geliş açısı**:
   $\theta = \operatorname{atan2}\left(\sqrt{x^2+y^2},\ z\right)$
2. Lens, θ'yı görüntü merkezinden bir **yarıçapa** çevirir: $r(\theta)$
   (piksel).
3. Nokta, ışının azimut yönünde o yarıçapa yerleşir:

$$u = c_x + r(\theta)\,\frac{x}{\sqrt{x^2+y^2}}, \qquad v = c_y + a \cdot r(\theta)\,\frac{y}{\sqrt{x^2+y^2}}$$

Burada $a$ en-boy oranıdır (piksellerin kare olmaması durumu için).

**Neden `atan2`?** OpenCV'nin `cv2.fisheye.projectPoints` fonksiyonu θ'yı
`atan(sqrt(x²+y²)/z)` ile hesaplar ve z < 0 olunca (90°'nin ötesi) yanlış
sonuç verir. 190° lenste görüntünün kenarı tam bu bölgededir. `atan2` ise
0–180° aralığının tamamında doğru çalışır.

### 4.2 İki lens modeli

Sadece $r(\theta)$ fonksiyonu modelden modele değişir:

| Model | Formül | Kullanıldığı yer |
|---|---|---|
| Kannala-Brandt (OpenCV fisheye) | $r = f_x\,\theta(1 + k_1\theta^2 + k_2\theta^4 + k_3\theta^6 + k_4\theta^8)$ | Sentetik veri seti |
| WoodScape `radial_poly` | $r = k_1\theta + k_2\theta^2 + k_3\theta^3 + k_4\theta^4$ | SynWoodScape |

Kod bunu nesne yönelimli bir tasarımla çözer:

- Ortak taban sınıf `FisheyeCamera`, projeksiyonu bir kez yazar.
- Alt sınıflar sadece `radius_from_theta` ve onun tersini tanımlar.

Projeksiyon, [camera_model.py:137](../surround_bowl/camera_model.py#L137):

```python
def project(self, points_world):
    pc = self.world_to_camera(points_world)
    x, y, z = pc[:, 0], pc[:, 1], pc[:, 2]
    r_xy = np.hypot(x, y)
    theta = np.arctan2(r_xy, z)                 # geliş açısı (0..pi)
    radius = self.radius_from_theta(theta)      # lens modeli: açı -> piksel

    # Optik eksen üzerindeki noktalar ana noktaya düşer (0'a bölmeyi önle).
    scale = np.where(r_xy > 1e-12, radius / np.maximum(r_xy, 1e-12), 0.0)
    u = self.cx + x * scale
    v = self.cy + self.aspect * y * scale
    uv = np.stack([u, v], axis=1)

    valid = ((theta <= self.theta_max)                       # FOV içinde mi?
             & (u >= 0.0) & (u <= self.width - 1.0)          # sensör içinde mi?
             & (v >= 0.0) & (v <= self.height - 1.0))
    return uv, theta, valid
```

İki modelin radyal fonksiyonu
([camera_model.py:244](../surround_bowl/camera_model.py#L244),
[camera_model.py:301](../surround_bowl/camera_model.py#L301)). Polinomlar
**Horner yöntemiyle** hesaplanır; daha az çarpma yapar ve sayısal olarak
daha kararlıdır:

```python
# Kannala-Brandt
def distort_theta(self, theta):
    t2 = theta * theta
    k1, k2, k3, k4 = self.k
    return theta * (1.0 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))

def radius_from_theta(self, theta):
    return self.fx * self.distort_theta(theta)

# WoodScape radial_poly
def radius_from_theta(self, theta):
    k1, k2, k3, k4 = self.coeffs
    return theta * (k1 + theta * (k2 + theta * (k3 + theta * k4)))
```

### 4.3 Ters projeksiyon ve Newton yöntemi

Ters yön de gerekir: bir pikselden hangi ışın çıkıyor? (Bölüm 7'de
pikselin FOV içinde olup olmadığını anlamak için kullanılır.)

- Pikselin merkeze uzaklığı $r$ bellidir.
- $r(\theta) = r^*$ denklemini θ için çözmemiz gerekir.
- Bu polinomun kapalı formda tersi yoktur; **Newton yöntemiyle** çözeriz:

$$\theta_{k+1} = \theta_k - \frac{r(\theta_k) - r^*}{r'(\theta_k)}$$

$r(\theta)$ kullanılan aralıkta monoton artan ve düzgün bir fonksiyondur,
bu yüzden 5–6 adımda makine hassasiyetinde yakınsar.
[camera_model.py:35](../surround_bowl/camera_model.py#L35):

```python
def invert_monotonic(func, derivative, target, initial, iterations=12):
    theta = np.array(initial, dtype=np.float64, copy=True)
    for _ in range(iterations):
        slope = derivative(theta)
        theta -= (func(theta) - target) / np.where(np.abs(slope) < 1e-9, 1e-9, slope)
        np.clip(theta, 0.0, np.pi, out=theta)
    return theta
```

θ bulunduktan sonra ışın, kamera çerçevesinde küresel koordinatlardan
kurulur ve R ile araç çerçevesine çevrilir
([camera_model.py:186](../surround_bowl/camera_model.py#L186)):

$$\vec{d}_{kamera} = \left(\frac{du}{r}\sin\theta,\ \frac{dv}{r}\sin\theta,\ \cos\theta\right)$$

> ✅ **Doğrulama:** Testler, projeksiyon → ters projeksiyon → projeksiyon
> zincirinin 10⁻⁶ pikselden küçük hatayla kendine döndüğünü kontrol eder.
> Ayrıca 90°'nin altında modelin OpenCV ile birebir aynı sonucu verdiğini
> doğrular ([tests/test_camera_model.py](../tests/test_camera_model.py)).

---

## 5. Bowl yüzeyi

### 5.1 Profil

Kase, bir **dönel yüzeydir**. Önce merkezden dışarı doğru bir yükseklik
profili $z(\rho)$ tanımlarız (ρ = merkezden yatay uzaklık), sonra bu profili
360° döndürürüz:

$$z(\rho) = \begin{cases} 0 & \rho \le R \quad\text{(düz zemin)} \\[4pt] H\left(\dfrac{\rho - R}{W}\right)^{p} & R < \rho \le R + W \quad\text{(duvar)} \end{cases}$$

| Parametre | Anlamı | Varsayılan (sentetik) | SynWoodScape |
|---|---|---|---|
| `flat_radius` R | Düz zeminin yarıçapı | 5.0 m | 6.0 m |
| `wall_extent` W | Duvarın yatay genişliği | 7.0 m | 8.0 m |
| `wall_height` H | Kenar yüksekliği | 5.0 m | 3.0 m |
| `curvature` p | Duvar eğriliği (1 = koni, 2 = parabol) | 2.0 | 2.0 |
| `aspect_y` | Elips oranı (yan / boy) | 0.8 | 0.8 |

**Neden p ≥ 1, varsayılan p = 2?** Duvarın zemine birleştiği noktada
eğimi $z'(R^+) = \frac{Hp}{W}\left(\frac{\rho-R}{W}\right)^{p-1}$'dir.

- p > 1 ise bu eğim sıfırdan başlar; zemin ile duvar **pürüzsüz (C¹)**
  birleşir ve görüntüde kırışık çizgi oluşmaz.
- p = 1 ise birleşme yerinde kırık bir kenar olur.
- p < 1'i kod reddeder.

**Neden elips?** Araç uzun ve dar. `aspect_y = 0.8` ile kase yanlarda daha
erken yükselir; yandaki park halindeki arabalar zemine yayılmak yerine
duvara düşer.

Yüzey noktaları ([bowl.py:101](../surround_bowl/bowl.py#L101)):

```python
def points(self, u, v):
    phi = 2.0 * np.pi * u                       # azimut: u in [0,1] -> 0..360 derece
    rho = self.radius_from_v(v)                 # yay uzunluğu -> yatay yarıçap
    x = rho * np.cos(phi)
    y = self.params.aspect_y * rho * np.sin(phi)   # elips
    z = self.profile_height(rho)
    return np.stack([x, y, z], axis=-1)
```

### 5.2 Yay uzunluğu parametrizasyonu

Yüzeyi iki parametreyle tarıyoruz: $u$ (azimut) ve $v$ (merkezden kenara).
Bu parametreler aynı zamanda **doku koordinatlarıdır**.

En basit seçim $v = \rho / (R+W)$ olurdu. Ama duvar dik yükseldiği için,
duvar bölgesinde ρ'daki küçük bir adım büyük bir 3D mesafeye karşılık gelir.
Duvar dokusu seyrek örneklenir ve bulanıklaşır.

Çözüm: $v$'yi profil boyunca **yay uzunluğu** olarak tanımlamak.

$$s(\rho) = \int_0^\rho \sqrt{1 + z'(\rho')^2}\, d\rho', \qquad v = \frac{s(\rho)}{s(R+W)}$$

Bu integral sayısal olarak hesaplanır: profil 4096 noktada örneklenir,
segment uzunlukları kümülatif toplanır. Ters dönüşüm ($v \to \rho$) ise
`np.interp` ile tablodan okunur
([bowl.py:46](../surround_bowl/bowl.py#L46)):

```python
rim_radius = params.flat_radius + params.wall_extent
self._rho_table = np.linspace(0.0, rim_radius, self._PROFILE_SAMPLES)
z_table = self.profile_height(self._rho_table)
segment = np.hypot(np.diff(self._rho_table), np.diff(z_table))    # her parçanın 3D uzunluğu
self._arc_table = np.concatenate([[0.0], np.cumsum(segment)])     # kümülatif yay uzunluğu
self.arc_length = float(self._arc_table[-1])

def radius_from_v(self, v):
    return np.interp(np.asarray(v) * self.arc_length, self._arc_table, self._rho_table)
```

Sonuç olarak her texel yüzeyde yaklaşık eşit 3D mesafe kaplar; zemin de
duvar da aynı yoğunlukta örneklenir. Test `test_arc_length_parameterisation_is_uniform`
bunu kontrol eder.

### 5.3 Mesh ve dikiş

Render için yüzeyi üçgenlere böleriz ([bowl.py:155](../surround_bowl/bowl.py#L155)):

- $(n_u+1) \times n_v$ köşe; varsayılan 257 × 128.
- Her dörtgen iki üçgene bölünür.

**Dikkat edilecek nokta:** azimutta u = 0 ile u = 1 aynı yerdir (0° = 360°).
O dikişteki son üçgen, doku koordinatını 0.99'dan 0.0'a "sarardı" ve tüm
dokuyu ters yönde gererdi. Bu yüzden ilk köşe sütunu u = 1 ile **kopyalanır**:
aynı 3D noktada iki farklı doku koordinatı olur.

Mesh kaba (256 × 128 köşe), doku ise yoğundur (4096 × 1024 texel).
Geometriyi kaba, rengi ince tutmak hem hızlı hem keskin bir sonuç verir.

---

## 6. Doku eşleme ve LUT

### 6.1 Texel nedir?

Bowl dokusu, $u \times v$ ızgarasına yayılmış bir görüntüdür
(4096 sütun × 1024 satır ≈ 4.2 milyon **texel**):

- 0. satır kasenin merkezi, son satır kenarı;
- 0. sütun aracın önü (azimut 0°), sütunlar sola doğru dönerek ilerler.

Her texel'in arkasında kase üzerinde bir 3D nokta vardır
([bowl.py:116](../surround_bowl/bowl.py#L116), `texel_grid`).

Bowl yönteminin özü şu cümledir:

> **Her texel'in 3D noktasını her kameraya projekte et ve o pikselin rengini al.**

Ödevdeki "her bowl köşesi için kameraya projekte et ve renk örnekle" adımı
budur. Köşe yerine texel kullanmak daha keskin sonuç verir.

### 6.2 LUT (look-up table)

Kalibrasyon ve kase sabit olduğundan, "texel (i, j) → kamera k'nın (u, v)
pikseli" eşlemesi **bir kez** hesaplanıp tabloda saklanır
([projection_lut.py:59](../surround_bowl/projection_lut.py#L59)):

```python
for row in range(0, height, chunk_rows):            # belleği sınırlamak için parça parça
    rows = slice(row, min(row + chunk_rows, height))
    block = texel_points[rows].reshape(-1, 3)
    uv, theta, ok = camera.project(block)            # bölüm 4'teki projeksiyon
    shape = (rows.stop - rows.start, width)
    # Geçersiz texel'ler görüntü dışını gösterir; remap orada 0 döndürür.
    map_x[rows] = np.where(ok, uv[:, 0], -1.0).reshape(shape)
    map_y[rows] = np.where(ok, uv[:, 1], -1.0).reshape(shape)
    theta_ratio[rows] = np.minimum(theta / camera.theta_max, 1.0).reshape(shape)
    valid[rows] = ok.reshape(shape)

# Sabit noktalı haritalar cv2.remap'i ~2 kat hızlandırır.
map1, map2 = cv2.convertMaps(map_x, map_y, cv2.CV_16SC2)
```

Her karede doku şöyle üretilir ([projection_lut.py:45](../surround_bowl/projection_lut.py#L45)):

```python
cv2.remap(image, self.map1, self.map2, cv2.INTER_LINEAR,
          borderMode=cv2.BORDER_CONSTANT, borderValue=0)
```

`cv2.remap` her çıktı pikseli için "kaynakta şu (x, y)'ye bak ve bilineer
interpolasyonla oku" der. Dört kamera için toplam yaklaşık 23 ms sürer.

LUT ayrıca `theta_ratio`'yu (θ / θ_max) da saklar. Bu değer harmanlamada
"hangi kamera bu noktayı daha iyi görüyor" sorusunun cevabı olacak.

> 🧠 **Sezgi:** LUT, ağır geometriyi (trigonometri, Newton, matris
> çarpımı) kurulum aşamasına taşır. Her karede sadece bellek kopyalama kalır.
> Gerçek araçlarda bu iş GPU'da texture lookup ile yapılır.

---

## 7. Harmanlama (blending)

### 7.1 Problem

Komşu kameralar bazı bölgeleri birlikte görür (**örtüşme**). Bu bölgelerde
her texel için birden fazla renk adayı vardır. Hangisini kullanalım?

- **Sert kesim** (tek kamera seç): dikiş yerinde keskin bir çizgi görünür.
- **Yumuşak geçiş** (ortalama al): zemin üstündeki nesneler çift görünür
  (**hayalet / ghosting**).

Ağırlık formülümüz bu iki uç arasında ayarlanabilir bir denge kurar:

$$w_i(X) = f_i(X)\cdot\left(1 - \frac{\theta_i(X)}{\theta_{max}}\right)^{p}, \qquad \hat w_i = \frac{w_i}{\sum_j w_j}$$

### 7.2 Birinci terim: tüy (feather) $f_i$

Bir kameranın kullanılabilir pikselleri üç koşulu sağlamalı:

- fisheye dairesinin içinde olmalı (θ ≤ θ_max);
- sensörün içinde olmalı;
- **kendi aracımızın gövdesi olmamalı** (ego maskesi).

Bu bölgenin sınırına yaklaştıkça ağırlık yumuşakça 0'a inmeli; yoksa kapsama
bittiği yerde sert bir kenar oluşur.
[blending.py:48](../surround_bowl/blending.py#L48):

```python
def feather_map(usable, feather_px):
    padded = np.pad(usable.astype(np.uint8), 1)          # sensör kenarı da sınır sayılsın
    distance = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
    ramp = np.clip(distance / max(feather_px, 1e-6), 0.0, 1.0)
    return (ramp * ramp * (3.0 - 2.0 * ramp)).astype(np.float32)   # smoothstep
```

- **Distance transform:** her piksel için en yakın "kullanılamaz" piksele
  olan Öklid uzaklığı.
- Uzaklık `feather_px` (40 px) üzerinden 0–1 aralığına ölçeklenir.
- **Smoothstep** $s(t) = 3t^2 - 2t^3$ uygulanır. Rampanın uçlarında türevi
  sıfırdır, böylece geçişin başında ve sonunda görünür çizgiler
  (Mach bantları) oluşmaz.

Bu harita görüntü uzayında hesaplanır, sonra LUT ile dokuya taşınır
(`texture_feathers`).

### 7.3 İkinci terim: açısal tercih

$\left(1 - \theta/\theta_{max}\right)^p$ terimi, noktayı **optik eksenine
daha yakın gören** kamerayı tercih eder. Lens merkezine yakın bölgede
çözünürlük daha yüksek, bozulma daha azdır.

Üs p (`sharpness`) geçişin genişliğini belirler:

| p | Sonuç |
|---|---|
| 1 | Çok geniş geçiş, belirgin hayaletler |
| 4 (varsayılan) | Dengeli |
| 32 | Neredeyse sert dikiş; nesneler ikiye bölünebilir |

| p = 1 | p = 4 | p = 32 |
|---|---|---|
| ![](figures/sharp_1.png) | ![](figures/sharp_4.png) | ![](figures/sharp_32.png) |

*Ön-sağ örtüşmesindeki yaya silindiri: p arttıkça hayalet kaybolur, dikiş
sertleşir.*

### 7.4 Normalizasyon ve bir hata hikâyesi

Ağırlıkları doğrudan `w / sum(w)` ile normalize ettiğimizde, p = 32'de büyük
siyah delikler oluştu. Nedeni sayısal **underflow**:

- Örtüşme bölgesinde iki kamera da noktayı büyük açıyla görür, örneğin
  θ/θ_max = 0.97.
- $0.03^{32} \approx 10^{-49}$. Bu, float32'nin temsil edebileceği en küçük
  sayının altında kalır ve **sıfıra yuvarlanır**.
- İki ağırlık da 0 olunca toplam 0 olur ve görünen bölge "kimse görmüyor"
  diye işaretlenir.

Çözüm, işlemi **log uzayında** yapmak ve en büyük değeri çıkarmak (softmax
hilesi). [blending.py:84](../surround_bowl/blending.py#L84):

```python
# log w_i = log f_i + p * log(1 - theta_i / theta_max); kullanılamazsa -inf.
log_w = np.full((len(luts),) + feathers.shape[1:], -np.inf, dtype=np.float32)
for i, (lut, feather) in enumerate(zip(luts, feathers)):
    usable = feather > 0
    angular = np.clip(1.0 - lut.theta_ratio[usable], 1e-6, 1.0)
    log_w[i][usable] = np.log(feather[usable]) + sharpness * np.log(angular)

best = log_w.max(axis=0)
coverage = np.isfinite(best)                          # en az bir kamera görüyor mu?
shifted = np.exp(log_w - np.where(coverage, best, 0.0))   # en büyüğü exp(0)=1 olur
weights = shifted / np.maximum(shifted.sum(axis=0), 1e-30)
```

$\hat w_i = \dfrac{e^{\ell_i - \ell_{max}}}{\sum_j e^{\ell_j - \ell_{max}}}$
matematiksel olarak $\dfrac{w_i}{\sum w_j}$ ile aynıdır. Ama en büyük terim
her zaman $e^0 = 1$ olduğu için hiçbir zaman underflow olmaz. Kapsama
artık toplamdan değil, "en az bir kamera geçerli mi" sorusundan çıkıyor.
Bu hata için bir regresyon testi de var:
`test_extreme_sharpness_does_not_lose_coverage`.

![Harmanlama haritası](figures/blend_map.png)

*Ağırlık haritası: kırmızı ön, mavi arka, yeşil sol, sarı sağ. Dikişler
aracın köşelerinden çapraz yayılıyor; ortadaki koyu dikdörtgen aracın
altındaki görünmeyen bölge.*

---

## 8. Fotometrik telafi

### 8.1 Problem

Her kamera kendi otomatik pozlamasını ve beyaz dengesini yapar. Aynı asfalt
bir kamerada daha parlak, diğerinde daha mavimsi görünür. Harmanlama bu farkı
sadece yayar; dikiş yerinde renk bandı kalır. Çözüm, her kamera i için bir
RGB kazancı $g_i$ tahmin etmektir.

### 8.2 Formül (Brown & Lowe, 2007)

Kamera i ile j'nin örtüştüğü bölgede:

- $\mu_{ij}$: kamera i'nin o bölgedeki ortalama rengi;
- $\mu_{ji}$: kamera j'nin aynı bölgedeki ortalama rengi.

Doğru kazançlar bunları eşitlemeli: $g_i\mu_{ij} \approx g_j\mu_{ji}$. Her
renk kanalı için şu enerjiyi küçültürüz:

$$E(g) = \sum_{i<j} a_{ij}\,(g_i\mu_{ij} - g_j\mu_{ji})^2 \;+\; \lambda m^2 \sum_i (g_i - 1)^2$$

- $a_{ij}$: o örtüşmenin örnek sayısı payı (büyük örtüşmeler daha önemli).
- İkinci terim bir **ön bilgi** (prior). Onsuz $g = 0$ "mükemmel" bir
  çözüm olurdu; prior kazançları 1 civarında tutar. $m$ ortalama parlaklıktır
  ve λ'yı ölçekten bağımsız yapar.

$E$, g'ye göre **ikinci derecedendir**. Türevini sıfıra eşitlersek bir
doğrusal sistem çıkar:

$$\frac{\partial E}{\partial g_i} = 0 \;\Rightarrow\; \Big(\lambda m^2 + \sum_j a_{ij}\mu_{ij}^2\Big)g_i - \sum_j a_{ij}\mu_{ij}\mu_{ji}\,g_j = \lambda m^2$$

Bu 4×4'lük sistem `np.linalg.solve` ile çözülür
([photometric.py:88](../surround_bowl/photometric.py#L88)):

```python
reg = self.prior * mean_level ** 2                 # lambda * m^2
a_mat = np.eye(n) * reg
b_vec = np.full(n, reg)
for i, j, count, mu_ij, mu_ji in stats:
    a = count / total
    # a * (g_i mu_ij - g_j mu_ji)^2 teriminin normal denklemleri
    a_mat[i, i] += a * mu_ij[c] ** 2
    a_mat[j, j] += a * mu_ji[c] ** 2
    a_mat[i, j] -= a * mu_ij[c] * mu_ji[c]
    a_mat[j, i] -= a * mu_ij[c] * mu_ji[c]
gains[:, c] = np.linalg.solve(a_mat, b_vec)
```

### 8.3 Hangi texel'leri kullanıyoruz?

**Sadece düz zemin.** Zeminde kase gerçek geometriyle örtüşür; iki kamera
gerçekten aynı noktaya bakar. Duvarlarda paralaks yüzünden farklı nesneleri
görürler.

**Örnekler sabittir.** Örtüşme bölgeleri geometriden çıktığı için örnek
indeksleri (çift başına en fazla 100 bin) kurulumda bir kez seçilir.

**Aykırı değerler elenir.** Zemin üstünde duran bir araba, iki kamerada
farklı zemin texel'lerine düşer. SynWoodScape'te beyaz bir araba bir kazancı
1.16'ya saptırdı. Çözüm, **medyan ± 3·MAD** testiyle tutarsız örnekleri
atmak ([photometric.py:68](../surround_bowl/photometric.py#L68)):

```python
ratio = np.log(ci.mean(axis=1) + 1.0) - np.log(cj.mean(axis=1) + 1.0)   # log parlaklık oranı
median = np.median(ratio)
spread = 1.4826 * np.median(np.abs(ratio - median)) + 1e-6   # MAD -> std tahmini
return np.abs(ratio - median) < k * spread
```

MAD (median absolute deviation), ortalama ve standart sapmadan farklı olarak
aykırı değerlerden etkilenmez. 1.4826 çarpanı, normal dağılımda MAD'i
standart sapmaya çevirir.

**Sonuç:** Sentetik veride dikiş renk hatası 8.6'dan **4.6'ya** iner (8-bit
ölçekte ortalama mutlak fark). Tahmin edilen kazançlar gerçek değerlere
**%1.3** yakınlıkta.

---

## 9. Stitcher: parçaları birleştirmek

`SurroundViewStitcher`, kurulum aşamasında bölüm 5–8'deki her şeyi bir kez
hesaplar ([stitcher.py:86](../surround_bowl/stitcher.py#L86)). Her karede
çağrılan `stitch` fonksiyonu ise kısadır
([stitcher.py:130](../surround_bowl/stitcher.py#L130)):

```python
warped = self.warp(images)                       # 4 x cv2.remap  (bölüm 6)
gains = self.gain_compensator.estimate(warped)   # 4x3 kazanç     (bölüm 8)

accum = np.zeros(warped[0].shape, dtype=np.float32)
for image, weight, gain, ranges in zip(warped, self.weights, gains, self._supports):
    gain = gain.astype(np.float32)
    for c0, c1 in ranges:
        # Ağırlık ve RGB kazancı tek bir çarpana katlanır.
        accum[:, c0:c1] += image[:, c0:c1] * (weight[:, c0:c1, None] * gain)
accum[~self.coverage] = UNSEEN_COLOR             # aracın altı: kimse görmüyor
texture = np.clip(accum + 0.5, 0, 255).astype(np.uint8)
```

Formül olarak: $\text{doku}(X) = \sum_i \hat w_i(X)\, g_i\, I_i(\text{LUT}_i(X))$.

**Performans optimizasyonu (`support_column_ranges`):** Her kamera kasenin
sadece bir azimut dilimini görür (dokunun yaklaşık üçte biri). Toplama
işlemi sadece kameranın ağırlığının sıfırdan büyük olduğu sütunlarda yapılır.
Ön kamera u = 0 dikişini kestiği için iki aralık alır.

Bu optimizasyon ve kazanç tahmininde sadece örneklenen texel'lerin float'a
çevrilmesi, kare süresini 256 ms'den **~120 ms'ye** indirdi.

---

## 10. 3D görüntüleme

[viewer.py](../surround_bowl/viewer.py), PyVista (VTK) ile kaseyi çizer.

**Mesh ve doku.** Bölüm 5.3'teki köşeler, üçgenler ve (u, v) doku
koordinatları bir `PolyData`'ya yüklenir. Doku, her kare değiştiğinde
sadece yeniden yüklenir.

**Doku yönü tuzağı.** `pv.Texture(array)`, dizinin 0. satırını görüntünün
*üstü* (t = 1) kabul eder. Bizim dokumuzda 0. satır kasenin merkezi (v = 0).
Bu yüzden dokuyu dikey çeviririz ([viewer.py:52](../surround_bowl/viewer.py#L52)):

```python
tex = pv.Texture(np.ascontiguousarray(np.flipud(texture)))
tex.interpolate = True
tex.mipmap = True    # uzak, dik duvarlarda aliasing'i azaltır
```

**Işıklandırma kapalı** (`lighting=False`). Doku zaten kameraların gördüğü
gerçek rengi taşır; üstüne gölgelendirme eklemek yanlış olur.

**Sanal kamera.**

- Fare: sol sürükle döndürür, tekerlek yakınlaştırır, shift + sürükle
  kaydırır.
- Hazır açılar: `1`–`6` (kuş bakışı, takip, ön, sol, sağ, çapraz).

**VTK tuş tuzağı.** VTK'nın kendi tek tuş kısayolları vardır: `3` stereo
moda geçer, `w` tel kafes moduna geçer. Bizim `3` tuşumuz basılınca ikisi
birden çalışıyordu. `CharEvent`'e boş bir dinleyici eklemek VTK'nın
varsayılan davranışını kapatır ([viewer.py:174](../surround_bowl/viewer.py#L174)).

**Görüntüleyici stitching'den habersizdir.** Dokuları `texture_provider`
adlı bir fonksiyondan ister ([main.py:83](../surround_bowl/main.py#L83)).
Bu fonksiyon kareleri önbelleğe alır; aynı kareye dönüldüğünde yeniden
hesaplama yapılmaz.

---

## 11. Değerlendirme ve sonuçlar

Çalıştırmak için:

```bash
.venv/bin/python -m surround_bowl.evaluate --dataset data/synthetic
.venv/bin/python -m surround_bowl.evaluate --dataset data/synwoodscape --config config/synwoodscape.json
```

### 11.1 Ölçütler

| Ölçüt | Neyi ölçer | Nasıl |
|---|---|---|
| **Dikiş renk hatası** | Pozlama uyumu | Zemin örtüşmelerinde iki kameranın ortalama mutlak renk farkı |
| **Gradyan NCC** | Geometrik hizalama | Örtüşmelerde iki kameranın gradyan (kenar) haritalarının normalize çapraz korelasyonu. Gradyan kullanıldığı için pozlamadan etkilenmez |
| **Kazanç hatası** | Telafinin doğruluğu | Tahmin edilen ve gerçek göreli kazanç farkı (sadece sentetik veride gerçek değer bilinir) |
| **Kalibrasyon hassasiyeti** | Sağlamlık | Sol kameranın yaw açısına 1° hata eklenince NCC ne kadar düşüyor |
| **BEV karşılaştırması** | Gerçeğe yakınlık | Dokunun zemin kısmı, gerçek kuş bakışı kamerasının geometrisinde render edilir ([bev.py:70](../surround_bowl/bev.py#L70)) ve gerçek görüntüyle sadece yol/şerit/kaldırım piksellerinde karşılaştırılır |

NCC (normalized cross-correlation), iki sinyalin ortalamalarını çıkarıp
normalize ettikten sonraki benzerliğidir. 1 tam uyum, 0 ilişkisizlik
demektir:

$$\text{NCC}(a,b) = \frac{\sum (a-\bar a)(b-\bar b)}{\sqrt{\sum(a-\bar a)^2 \sum(b-\bar b)^2}}$$

### 11.2 Sonuçlar

**Sentetik veri seti** (8 kare):

| Ölçüt | Değer |
|---|---|
| Dikiş hatası: telafisiz → telafili | 8.58 → **4.59** |
| Kazanç hatası (ortalama mutlak) | **0.013** |
| Hizalama NCC: doğru kalibrasyon → 1° yaw hatası | **0.84 → 0.52** |
| Kurulum / kare süresi | 2.2 s / ~120 ms |

**SynWoodScape** (20 örnek, `config/synwoodscape.json`):

| Ölçüt | Değer |
|---|---|
| BEV gradyan NCC | **0.63** (tek tek karelerde 0.84'e kadar) |
| BEV ortalama mutlak hata | 18.4 |
| Kare süresi | ~160 ms |

1° kalibrasyon hatasıyla NCC'nin 0.84'ten 0.52'ye düşmesi önemli bir ders:
**bowl yöntemi kalibrasyona çok duyarlıdır.**

---

## 12. Veri setleri nasıl hazırlandı

> Veri üretme ve indirme kodu depodan çıkarıldı. Uygulama artık hazır veriyi
> paylaşılan zip'ten okur. Çıkarılan kod git geçmişinde, `8042b71`
> commit'inde durur. Görmek için: `git show 8042b71 --stat`.

### 12.1 Sentetik veri seti

Kalibrasyonu birebir bilinen bir veri seti için NumPy ile küçük bir **ışın
izleyici (ray tracer)** yazılmıştı. Her kamera pikseli için:

1. Pikselden ışın çıkarılır (bölüm 4.3'teki ters projeksiyon).
2. Işın analitik nesnelerle kesiştirilir: zemin düzlemi, kutular, silindirler
   ve binalar. Kendi aracımız da sahnede bir kutu olarak bulunur, böylece ego
   maskesi kendiliğinden çıkar.
3. Lambert gölgelendirmesi ve sert gölgeler hesaplanır.
4. Gerçek kameraları taklit eden bozulmalar eklenir: kamera başına farklı
   RGB kazancı, vinyetleme, gürültü ve gamma.

Kazançlar bilindiği için fotometrik telafinin doğruluğu ölçülebildi
(bölüm 11).

### 12.2 SynWoodScape

WoodScape'in CARLA simülatöründe üretilmiş sentetik versiyonu:

- her örnekte 4 fisheye görüntü ve 15 m yükseklikten çekilmiş **gerçek bir
  kuş bakışı (BEV)** görüntüsü;
- semantik etiketler (sınıf 24 = ego araç).

**Kısmi indirme.** Veri seti tek bir 43.7 GB'lık zip. ZIP dosyaları
içindekiler listesini dosyanın sonunda tutar ve Google Drive HTTP range
isteklerini destekler. Uzak dosyayı Python'un `zipfile` modülüne "aranabilir
dosya" gibi göstererek önce sadece içindekiler listesi (7 MB), sonra sadece
gereken dosyalar çekildi: 20 örnek için 248 MB.

**Yayınlanan kalibrasyondaki iki hata.** İlk denemede şerit çizgileri kamera
sınırlarında kopuyordu. Teşhis için:

- Kamera piksellerindeki "şerit çizgisi" etiketleri zemine projekte edildi.
- Her birinin BEV'deki en yakın şerit pikseline uzaklığı ölçüldü
  (**chamfer mesafesi**).
- Bu mesafe, kamera pozu üzerinde optimize edildi.

Optimize edilen açılar `mount_angles_from_rotation` ile ayrıştırıldığında
tablo ortaya çıktı:

| Kamera | Yayınlanan roll | Optimize roll |
|---|---|---|
| ön | −2.4° | +2.6° |
| sol | −10.2° | +9.9° |
| sağ | +8.4° | −8.5° |

**Roll'un işareti terstir**; yaw ve pitch 1° içinde doğrudur. Muhtemelen
CARLA'nın sol-el koordinat sisteminden çevirirken roll unutulmuş. Ayrıca
ayna kameralarının konumu `[x, z, y]` sırasıyla yazılmış; olduğu gibi
okununca sol kamera yerin altında çıkıyor.

İki düzeltmenin etkisi:

| Kalibrasyon | Sol/sağ chamfer hatası | BEV NCC |
|---|---|---|
| Yayınlanan | ~18 px | 0.25 |
| Düzeltilmiş | ~1.6 px (≈ 5 cm) | 0.65 |

Paylaşılan `data/synwoodscape/calibration.json` düzeltilmiş kalibrasyondur.

![BEV karşılaştırması](figures/syn_bev_compare.png)

*Bu görsel lisans nedeniyle depoda yok. Veri elindeyse
`scripts/make_report_figures.py` ile yerelde üretilir.*

> ⚠️ **Lisans:** SynWoodScape verisi Université de Rouen Normandie ve
> ESIGELEC'e aittir. Kullanım için kurumla sözleşme gerekir
> (drv.pole-valorisation@univ-rouen.fr).

---

## 13. Sınırlamalar ve artefaktlar

1. **Yüksek nesnelerin bozulması (yöntemin doğası).**
   - Kase dışında kalan her şey kaseye "yapıştırılır".
   - Arkada-solda duran 4 m'lik direk, kuş bakışında uzun gri bir şerit
     olur.
   - Düz zemin içinde kalan park halindeki arabalar zemine yayılır.

2. **Hayalet / çift görüntü.** Örtüşmede iki kamera, 3D bir nesnenin kasede
   nereye düştüğü konusunda anlaşamaz. `sharpness` sadece hayalet ile sert
   dikiş arasında takas yapar; sorunu çözmez.

3. **Kalibrasyon hassasiyeti.** 1° hata NCC'yi 0.84'ten 0.52'ye düşürür.

4. **Aracın altı görünmez.** Hiçbir kamera orayı görmez; gri boyanır ve
   araç modeliyle örtülür.

5. **Uzaklıkla çözünürlük kaybı.** Kase kenarına yakın texel'ler çok az
   kamera pikselinden beslenir; uzak duvarlar bulanıktır.

6. **Vinyetleme telafi edilmez.** Kamera başına tek bir kazanç, lens kenarına
   doğru artan kararmayı modelleyemez.

7. **Kamera kapsamı.** SynWoodScape'in ayna kameraları 76° aşağı bakıyor; yan
   duvarların üst kısmı hiçbir kameraya girmiyor. Bu, alçak ve geniş bir
   kaseyle (H = 3 m) azaltıldı.

| R = 2.5 m | R = 9 m |
|---|---|
| ![](figures/bowl_small_flat.png) | ![](figures/bowl_large_flat.png) |

*Küçük zeminde yol çizgileri erken bükülür. Büyük zeminde ise yakındaki
nesneler zemine yayılır. En iyi R, en yakın yüksek nesnenin uzaklığı
civarındadır.*

---

## 14. Kodu okuma sırası, sorular ve alıştırmalar

### 14.1 Önerilen okuma sırası

1. [config.py](../surround_bowl/config.py): tüm parametreler tek yerde.
2. [geometry.py](../surround_bowl/geometry.py): çerçeveler ve dönüşler.
3. [camera_model.py](../surround_bowl/camera_model.py): önce
   `FisheyeCamera.project`, sonra iki alt sınıf.
4. [bowl.py](../surround_bowl/bowl.py): `profile_height` → `__init__` →
   `points` → `texel_grid` → `mesh`.
5. [projection_lut.py](../surround_bowl/projection_lut.py)
6. [blending.py](../surround_bowl/blending.py)
7. [photometric.py](../surround_bowl/photometric.py)
8. [stitcher.py](../surround_bowl/stitcher.py): yukarıdakilerin hepsi
   burada birleşir.
9. [main.py](../surround_bowl/main.py) ve [viewer.py](../surround_bowl/viewer.py)
10. [evaluate.py](../surround_bowl/evaluate.py) ve [bev.py](../surround_bowl/bev.py)
11. [tests/](../tests): her modülün beklenen davranışının çalıştırılabilir
    tanımı.

### 14.2 Kendini test et

<details><summary>1. Neden düz bir zemin düzlemi yerine kase kullanıyoruz?</summary>

Düz düzlemde uzaktaki nesneler (binalar, gökyüzü) zemin üzerinde sonsuza
uzar; ufkun üstündeki hiçbir şey gösterilemez. Kasenin duvarları bunları
"yukarıda" tutar. Yakın çevrede ise taban düz olduğu için yol doğru
görünür.
</details>

<details><summary>2. θ'yı neden <code>atan2</code> ile hesaplıyoruz?</summary>

`atan(r/z)` z < 0'da (90°'nin ötesinde) yanlış sonuç verir. 190°'lik lensin
kenarı tam o bölgededir. `atan2(r, z)` ise 0–180° aralığının tamamında
doğrudur.
</details>

<details><summary>3. v parametresi neden yay uzunluğu?</summary>

Duvar dik olduğu için ρ'daki küçük bir adım büyük bir 3D mesafeye karşılık
gelir. ρ ile parametrize edersek duvar seyrek örneklenir ve bulanık görünür.
Yay uzunluğu her texel'in eşit 3D mesafe kaplamasını sağlar.
</details>

<details><summary>4. LUT neyi hızlandırır, ne zaman yeniden hesaplanmalı?</summary>

Projeksiyon matematiğini (trigonometri, Newton) her kareden kurulum aşamasına
taşır; her kare sadece `cv2.remap` olur. Kalibrasyon veya bowl parametreleri
değişince yeniden hesaplanmalıdır.
</details>

<details><summary>5. Harmanlamada <code>sharpness</code> artarsa ne olur?</summary>

Geçiş bandı daralır: hayaletler azalır ama dikiş sertleşir, nesneler ikiye
bölünebilir ve pozlama farkları daha görünür hale gelir.
</details>

<details><summary>6. Ağırlıkları neden log uzayında normalize ediyoruz?</summary>

Büyük üslerde $(1-\theta/\theta_{max})^p$ float32'de sıfıra yuvarlanır
(underflow). Log uzayında en büyük terimi çıkarmak, en büyük ağırlığı
$e^0 = 1$ yapar; matematiksel sonuç aynıdır ama sayısal olarak güvenlidir.
</details>

<details><summary>7. Kazanç tahmininde neden sadece zemin texel'leri ve neden bir prior?</summary>

Sadece zeminde kase gerçek geometriyle örtüşür; iki kamera gerçekten aynı
noktayı görür. Prior olmadan g = 0 enerjiyi sıfırlayan anlamsız bir çözüm
olurdu; prior kazançları 1 civarında tutar.
</details>

<details><summary>8. SynWoodScape'teki hata neden sadece ayna kameralarında belirgindi?</summary>

Hata roll açısının işaretindeydi. Ön ve arka kameralarda roll ≈ 0 olduğu
için işaretin ters olması fark etmez. Ayna kameralarında roll ±10°
civarında, bu yüzden 20°'lik bir hataya dönüştü.
</details>

### 14.3 Alıştırmalar

1. **Bowl şekli.** `--flat-radius 3`, `--flat-radius 8`, `--wall-height 1`
   ve `--curvature 4` ile çalıştır; `2` (takip görünümü) ve `1` (kuş bakışı)
   ile karşılaştır. Hangi ayar yakındaki arabaları en az bozuyor?

2. **Harmanlama.** `--sharpness 1` ve `--sharpness 32` ile `o` tuşundaki
   ağırlık haritasına bak. Dikiş bandının genişliği nasıl değişiyor?

3. **Kalibrasyon hassasiyeti.** `evaluate.py`'yi `--perturb-deg 0.5` ve
   `--perturb-deg 2` ile çalıştır. NCC açıya göre nasıl değişiyor?

4. **Fotometrik telafi.** Görüntüleyicide `g` tuşuyla telafiyi aç/kapa.
   Sentetik veride en çok nerede fark ediliyor? (İpucu: arka köşelerdeki
   asfalt.)

5. **Kod okuma.** `test_floor_uv_inverts_points` testini oku ve
   `BowlSurface.floor_uv`'nin neden sadece düz zeminde `points`'in tersi
   olduğunu açıkla.

6. **İleri seviye.** `compute_blend_weights`'e üçüncü bir terim ekle:
   noktanın kameraya olan uzaklığı. Yakın kamerayı tercih etmek hayaletleri
   nasıl etkiliyor?

---

## 15. Sözlük

| Türkçe | İngilizce | Açıklama |
|---|---|---|
| Kase / bowl | Bowl | Görüntülerin yansıtıldığı, tabanı düz, kenarları kıvrık yüzey |
| Balık gözü lens | Fisheye lens | 180° üzeri görüş açılı lens |
| Geliş açısı | Incidence angle (θ) | Işının optik eksenle yaptığı açı |
| İç parametreler | Intrinsics | Odak, ana nokta, bozulma katsayıları |
| Dış parametreler | Extrinsics | Kameranın araçtaki konumu ve yönelimi |
| Texel | Texel | Doku (texture) pikseli |
| LUT | Look-up table | Önceden hesaplanmış eşleme tablosu |
| Harmanlama | Blending | Örtüşen kameraları ağırlıklı karıştırma |
| Tüy / feather | Feathering | Sınıra doğru ağırlığın yumuşakça azalması |
| Dikiş | Seam | İki kameranın birleştiği çizgi |
| Hayalet | Ghosting | Bir nesnenin çift ve yarı saydam görünmesi |
| Paralaks | Parallax | Farklı konumdan bakınca nesnenin kayması |
| Kazanç telafisi | Gain compensation | Kameralar arası pozlama eşitleme |
| Kuş bakışı | Bird's-eye view (BEV) | Tepeden aşağı görünüm |
| Ego araç | Ego vehicle | Kameraların takılı olduğu kendi aracımız |
| Chamfer mesafesi | Chamfer distance | İki nokta/çizgi kümesi arası ortalama en yakın uzaklık |
| NCC | Normalized cross-correlation | Normalize edilmiş benzerlik ölçüsü, −1..1 |
| MAD | Median absolute deviation | Aykırı değerlere dayanıklı yayılım ölçüsü |
