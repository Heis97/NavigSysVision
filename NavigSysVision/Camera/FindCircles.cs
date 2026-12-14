using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using Emgu.CV;
using Emgu.CV.CvEnum;
using Emgu.CV.Structure;
using Emgu.CV.Util;
using System.Drawing;

namespace opengl3
{
    public class ContourCV
    {
        public VectorOfPoint cont_orig;
        public double perim;
        public double area;
        public double fig;//  fig = area/perim
        public double sumhu;
        Moments moments;
        public System.Drawing.PointF pc;
        /// <summary>субпиксельные точки границы круга (заполняет SubPixCircle.refine), null если уточнение не удалось</summary>
        public double[] edge_x;
        public double[] edge_y;
        public ContourCV(VectorOfPoint cont)
        {
            area = CvInvoke.ContourArea(cont);
            perim = CvInvoke.ArcLength(cont, true);
            if (perim != 0)
            {
                fig = 1000 * area / (perim * perim);
                //Console.WriteLine("fig "+ fig);
                // pc = FindCircles.findCentrCont(cont);
            }
            cont_orig = cont;

        }
        public static void comp_cents(ref ContourCV[] cts)
        {
            for (int i = 0; i < cts.Length; i++)
            {
                cts[i].pc = cts[i].findCentrCont(cts[i].cont_orig);
                cts[i].sumhu = sumHuMom(cts[i].cont_orig, cts[i].moments);
            }
        }

        public static void comp_cents_lite(ref ContourCV[] cts)
        {
            for (int i = 0; i < cts.Length; i++)
            {
                cts[i].pc = cts[i].findCentrCont(cts[i].cont_orig);
            }
        }
        public System.Drawing.PointF findCentrCont(VectorOfPoint contour)
        {

            var M = CvInvoke.Moments(contour);
            var cX = M.M10 / M.M00;
            var cY = M.M01 / M.M00;
            var p = new System.Drawing.PointF((float)cX, (float)cY);
            moments = M;
            return p;
        }
        static public ContourCV[] contourCVs(VectorOfVectorOfPoint conts)
        {
            var conts_cv = new List<ContourCV>();
            for (int i = 0; i < conts.Size; i++)
            {
                conts_cv.Add(new ContourCV(conts[i]));
            }
            return conts_cv.ToArray();
        }

        static public ContourCV[] size_filter(ContourCV[] contours, double min_size = double.MinValue, double max_size = double.MaxValue)
        {
            var filtr_conts = new List<ContourCV>();
            for (int i = 0; i < contours.Length; i++)
            {
                if (contours[i].area > min_size && contours[i].area < max_size)
                {
                    filtr_conts.Add(contours[i]);
                }
            }
            return filtr_conts.ToArray();
        }
        static public ContourCV[] figure_filter(ContourCV[] contours, double min_size = double.MinValue, double max_size = double.MaxValue)
        {
            var filtr_conts = new List<ContourCV>();
            for (int i = 0; i < contours.Length; i++)
            {
                if (contours[i].fig > min_size && contours[i].fig < max_size)
                {
                    filtr_conts.Add(contours[i]);
                }
            }
            return filtr_conts.ToArray();
        }

        static public ContourCV[] only_same_centres(ContourCV[] contours, double max_dist)
        {
            var filtr_conts = new List<ContourCV>();



            for (int i = 0; i < contours.Length; i++)
            {
                bool same_place = false;
                for (int j = 0; j < contours.Length; j++)
                {
                    if (i != j)
                    {
                        if (dist(contours[i].pc, contours[j].pc) < max_dist)
                        {
                            same_place = true;
                        }
                    }
                }


                if (same_place)
                {
                    filtr_conts.Add(contours[i]);
                }
            }
            return filtr_conts.ToArray();
        }

        static public ContourCV[] only_same_centres_v2(ContourCV[] contours, double max_dist)
        {
            var filtr_conts = new List<ContourCV>();

            var conts_used = new bool[contours.Length];
            for (int i = 0; i < contours.Length; i++)
            {
                conts_used[i] = false;
            }



            for (int i = 0; i < contours.Length; i++)
            {
                double min_dist = double.MaxValue;
                int i_min = -1;
                int j_min = -1;

                for (int j = 0; j < contours.Length; j++)
                {
                    if (i != j && !conts_used[i] && !conts_used[j])
                    {
                        var cur_dist = dist(contours[i].pc, contours[j].pc);
                        if (cur_dist < min_dist)
                        {
                            min_dist = cur_dist;
                            i_min = i;
                            j_min = j;
                        }

                    }
                }


                if (min_dist < max_dist)
                {
                    if (contours[i_min].area > contours[j_min].area) filtr_conts.Add(contours[j_min]);
                    else filtr_conts.Add(contours[i_min]);
                    conts_used[i_min] = true;
                    conts_used[j_min] = true;
                }
            }
            return filtr_conts.ToArray();
        }
        public static ContourCV[] sameContours(ContourCV[] contours, double err_form = 0.115, double err_area = 0.85)
        {
            var clasters = new List<List<ContourCV>>();
            // Console.WriteLine("------------------------");
            for (int i = 0; i < contours.Length; i++)
            {

                if (i == 0)
                {
                    clasters.Add(new List<ContourCV>());
                    clasters[clasters.Count - 1].Add(contours[i]);
                }
                else
                {
                    bool added = false;
                    for (int j = 0; j < clasters.Count; j++)
                    {
                        var area_cur = contours[i].area;

                        var area_clast = AreaAver(clasters[j].ToArray());

                        //Console.WriteLine(" i: " + i + " j: " + j + " area_clast: " + area_clast + " perim_clast: " + perim_clast + " area_cur: " + area_cur + " perim_cur: " + perim_cur);
                        var humomaver = HuMomAver(clasters[j].ToArray());
                        if (Math.Abs(contours[i].sumhu - humomaver) < humomaver * err_form &&
                            Math.Abs(area_cur - area_clast) < area_clast * err_area)
                        {
                            clasters[j].Add(contours[i]);
                            added = true;
                            break;
                        }
                    }
                    if (!added)
                    {
                        clasters.Add(new List<ContourCV>());
                        clasters[clasters.Count - 1].Add(contours[i]);
                    }
                }
            }

            int max = int.MinValue;
            int i_max = 0;
            for (int i = 0; i < clasters.Count; i++)
            {
                if (clasters[i].Count > max)
                {
                    i_max = i;
                    max = clasters[i].Count;
                }
                // Console.WriteLine("clasters[i].Size: "+ clasters[i].Size);
            }
            if (clasters.Count == 0)
            {
                return null;
            }
            return clasters[i_max].ToArray();
        }
        static public ContourCV[] filter_same_centres(ContourCV[] contours, double dist_same = 10)
        {
            if (contours == null) return null;
            if (contours.Length == 0) return null;
            var filtr_conts = new List<ContourCV>();
            filtr_conts.Add(contours[0]);
            for (int i = 1; i < contours.Length; i++)
            {
                bool same_place = false;
                for (int j = 0; j < filtr_conts.Count; j++)
                {
                    if (distContours(contours[i], filtr_conts[j]) < dist_same)
                    {
                        same_place = true;
                    }
                }
                if (!same_place)
                {
                    filtr_conts.Add(contours[i]);
                }
            }
            return filtr_conts.ToArray();
        }

        static public System.Drawing.PointF[] get_centres(ContourCV[] contours, double dist_same = 10)
        {
            if (contours == null) return null;
            if (contours.Length == 0) return null;
            var pcs = new System.Drawing.PointF[contours.Length];
            for (int i = 0; i < contours.Length; i++)
            {
                pcs[i] = contours[i].pc;
            }
            return pcs;
        }
        static public VectorOfVectorOfPoint get_conts(ContourCV[] contours, double dist_same = 10)
        {
            if (contours == null) return null;
            if (contours.Length == 0) return null;
            var conts = new VectorOfVectorOfPoint();
            for (int i = 0; i < contours.Length; i++)
            {
                conts.Push(contours[i].cont_orig);
            }
            return conts;
        }
        static double dist(System.Drawing.PointF p1, System.Drawing.PointF p2)
        {
            return Math.Sqrt((p1.X - p2.X) * (p1.X - p2.X) + (p1.Y - p2.Y) * (p1.Y - p2.Y));
        }

        static double distContours(ContourCV conts1, ContourCV conts2)
        {
            return dist(conts1.pc, conts2.pc);
        }
        public static double HuMomAver(ContourCV[] contours)
        {
            var mass_2 = 0d;
            for (int j = 0; j < contours.Length; j++)
            {
                mass_2 += contours[j].sumhu;
            }

            return mass_2 / contours.Length;
        }
        public static double AreaAver(ContourCV[] contours)
        {
            var mass_2 = 0d;
            for (int j = 0; j < contours.Length; j++)
            {
                mass_2 += contours[j].area;
            }

            return mass_2 / contours.Length;
        }
        static public double sumHuMom(VectorOfPoint cont, Moments M)
        {
            var ms = CvInvoke.HuMoments(M);

            var mass_2 = 0d;
            for (int j = 0; j < ms.Length; j++)
            {
                mass_2 += ms[j];
            }
            return mass_2;
        }

        static public ContourCV[] filter_alone_ps(ContourCV[] contours)
        {
            var filtr_conts = new List<ContourCV>();

            var min_dists = new double[contours.Length];

            for (int i = 0; i < contours.Length; i++)
            {
                min_dists[i] = double.MaxValue;

                for (int j = 0; j < contours.Length; j++)
                {
                    if (i != j)
                    {

                        var cur_dist = distContours(contours[i], contours[j]);
                        if (cur_dist < min_dists[i])
                        {
                            min_dists[i] = cur_dist;
                        }

                    }
                }
            }
            var sort_arr = (double[])min_dists.Clone();
            Array.Sort(sort_arr);
            if (contours.Length > 3)
            {
                var med_ind = (int)(contours.Length / 2);
                var min_dist_real = sort_arr[med_ind] * 1.2;
                for (int i = 0; i < min_dists.Length; i++)
                {
                    if (min_dists[i] < min_dist_real)
                    {
                        filtr_conts.Add(contours[i]);
                    }
                }

                return filtr_conts.ToArray();

            }


            return contours;
        }

        /// <summary>
        /// Оставляет только контуры шаблона: группу соседних контуров с одинаковым шагом и похожей площадью.
        /// Контуры соединяются, если расстояние между ними меньше link_k * местный шаг (расстояние до ближайшего соседа),
        /// местные шаги отличаются не больше чем в nn_ratio раз, площади - не больше чем в area_ratio раз.
        /// Из получившихся групп берётся та, где число контуров ближе к expected_count (при равенстве - самая регулярная).
        /// Работает, если лишние контуры не ближе ~2 шагов от шаблона (link_k должен быть меньше этого расстояния).
        /// </summary>
        /// <param name="expected_count">ожидаемое число кругов (Width*Height); 0 - взять самую большую группу</param>
        static public ContourCV[] filter_pattern_ps(ContourCV[] contours, int expected_count = 0,
            double link_k = 1.5, double nn_ratio = 1.5, double area_ratio = 2.5, bool debug = false)
        {
            if (contours == null || contours.Length < 4) return contours;
            int n = contours.Length;

            // местный шаг: расстояние до ближайшего соседа
            var nn = new double[n];
            for (int i = 0; i < n; i++)
            {
                nn[i] = double.MaxValue;
                for (int j = 0; j < n; j++)
                {
                    if (i == j) continue;
                    var d = distContours(contours[i], contours[j]);
                    if (d < nn[i]) nn[i] = d;
                }
            }

            // объединение соседей в группы (система непересекающихся множеств)
            var parent = new int[n];
            for (int i = 0; i < n; i++) parent[i] = i;
            Func<int, int> find = null;
            find = (int x) =>
            {
                while (parent[x] != x)
                {
                    parent[x] = parent[parent[x]];
                    x = parent[x];
                }
                return x;
            };

            for (int i = 0; i < n; i++)
            {
                for (int j = i + 1; j < n; j++)
                {
                    double lo = Math.Min(nn[i], nn[j]);
                    double hi = Math.Max(nn[i], nn[j]);
                    if (lo <= 0 || hi > nn_ratio * lo) continue;                         // разный шаг
                    if (distContours(contours[i], contours[j]) >= link_k * lo) continue;  // не соседи
                    double a_lo = Math.Min(contours[i].area, contours[j].area);
                    double a_hi = Math.Max(contours[i].area, contours[j].area);
                    if (a_lo <= 0 || a_hi > area_ratio * a_lo) continue;                 // разный размер
                    int ri = find(i), rj = find(j);
                    if (ri != rj) parent[ri] = rj;
                }
            }

            var groups = new Dictionary<int, List<int>>();
            for (int i = 0; i < n; i++)
            {
                int r = find(i);
                if (!groups.ContainsKey(r)) groups[r] = new List<int>();
                groups[r].Add(i);
            }

            // выбор группы шаблона
            List<int> best = null;
            int best_err = int.MaxValue;
            double best_cv = double.MaxValue;
            foreach (var g in groups.Values)
            {
                if (g.Count < 4) continue;
                double mean = 0;
                foreach (var i in g) mean += nn[i];
                mean /= g.Count;
                double var_ = 0;
                foreach (var i in g) var_ += (nn[i] - mean) * (nn[i] - mean);
                double cv = Math.Sqrt(var_ / g.Count) / mean;   // разброс шага в группе
                int err = expected_count > 0 ? Math.Abs(g.Count - expected_count) : -g.Count;
                if (debug) Console.WriteLine("filter_pattern_ps: group " + g.Count + " step " + Math.Round(mean, 1) + " cv " + Math.Round(cv, 3));
                if (err < best_err || (err == best_err && cv < best_cv))
                {
                    best_err = err;
                    best_cv = cv;
                    best = g;
                }
            }
            if (best == null) return new ContourCV[0];

            var res = new ContourCV[best.Count];
            for (int k = 0; k < best.Count; k++) res[k] = contours[best[k]];
            return res;
        }
    }
    /// <summary>
    /// Субпиксельное уточнение центров кругов.
    /// 1) refine: от грубого центра контура пускаются лучи, на каждом ищется положение перепада яркости
    ///    (центр тяжести пика производной профиля) на исходном, не размытом и не бинаризованном изображении;
    ///    по найденным точкам границы методом наименьших квадратов строится эллипс, его центр - новый центр.
    /// 2) perspective_correct: центр эллипса не совпадает с проекцией центра круга (перспективное смещение).
    ///    Когда сетка упорядочена, точки границы переносятся гомографией на плоскость шаблона, там находится
    ///    центр окружности и проецируется обратно в изображение.
    /// </summary>
    public static class SubPixCircle
    {
        const int N_RAYS = 72;        // число лучей
        const double STEP = 0.5;      // шаг вдоль луча, пикс
        const double W_IN = 2.5;      // окно поиска внутрь от грубого контура, пикс
        const double W_OUT = 6.5;     // окно поиска наружу (кольцо адаптивного порога лежит на тёмной стороне перепада)
        const double W_ITER = 3.0;    // окно на повторных итерациях
        const int MAX_ITERS = 3;
        const int MAX_SAMPLES = 24;
        const double MAX_OUTLIER = 1.0;   // допустимое отклонение радиуса от медианы соседних лучей, пикс

        static readonly double[] cosA = new double[N_RAYS];
        static readonly double[] sinA = new double[N_RAYS];
        static SubPixCircle()
        {
            for (int i = 0; i < N_RAYS; i++)
            {
                cosA[i] = Math.Cos(2 * Math.PI * i / N_RAYS);
                sinA[i] = Math.Sin(2 * Math.PI * i / N_RAYS);
            }
        }

        /// <summary>
        /// Уточняет pc у каждого контура. Контуры, для которых уточнение не удалось, сохраняют прежний центр.
        /// </summary>
        /// <param name="gray">исходное 8-битное одноканальное изображение (без размытия)</param>
        /// <returns>количество уточнённых центров</returns>
        public static int refine(Mat gray, ContourCV[] conts)
        {
            if (gray == null || conts == null || conts.Length == 0) return 0;
            if (gray.IsEmpty || gray.NumberOfChannels != 1) return 0;
            var g = gray.GetData() as byte[,];
            if (g == null) return 0;
            int n_ok = 0;
            for (int i = 0; i < conts.Length; i++)
            {
                if (refine_one(g, conts[i])) n_ok++;
            }
            return n_ok;
        }

        static double sample(byte[,] g, double x, double y)
        {
            int x0 = (int)x;
            int y0 = (int)y;
            double fx = x - x0;
            double fy = y - y0;
            return (g[y0, x0] * (1 - fx) + g[y0, x0 + 1] * fx) * (1 - fy)
                 + (g[y0 + 1, x0] * (1 - fx) + g[y0 + 1, x0 + 1] * fx) * fy;
        }

        static bool refine_one(byte[,] g, ContourCV cont)
        {
            cont.edge_x = null;
            cont.edge_y = null;
            if (cont.cont_orig == null) return false;
            int H = g.GetLength(0);
            int W = g.GetLength(1);

            var M = CvInvoke.Moments(cont.cont_orig);
            if (M.M00 <= 0) return false;
            double cx0 = M.M10 / M.M00;
            double cy0 = M.M01 / M.M00;
            // ковариация контура -> начальная форма (эллипс): радиус вдоль направления u равен 2/sqrt(u^T * S^-1 * u)
            double a = M.M20 / M.M00 - cx0 * cx0;
            double b = M.M11 / M.M00 - cx0 * cy0;
            double c = M.M02 / M.M00 - cy0 * cy0;
            double det = a * c - b * b;
            double r_eq = Math.Sqrt(M.M00 / Math.PI);

            double cx = cx0, cy = cy0;
            var rad = new double[N_RAYS];
            var ok = new bool[N_RAYS];
            var t_lo = new double[N_RAYS];
            var t_hi = new double[N_RAYS];
            var n_s = new int[N_RAYS];
            var prof = new double[N_RAYS, MAX_SAMPLES];
            var d = new double[MAX_SAMPLES];
            var peaks = new double[N_RAYS];
            var peaks_sort = new double[N_RAYS];
            var newr = new double[N_RAYS];
            var got = new bool[N_RAYS];
            var keep = new bool[N_RAYS];
            var v = new double[5];
            double[] ex = null, ey = null;

            for (int it = 0; it < MAX_ITERS; it++)
            {
                double t_max = 0;
                for (int i = 0; i < N_RAYS; i++)
                {
                    if (it == 0)
                    {
                        double q = c * cosA[i] * cosA[i] - 2 * b * cosA[i] * sinA[i] + a * sinA[i] * sinA[i];
                        rad[i] = (det > 1e-9 && q > 1e-9) ? 2 * Math.Sqrt(det / q) : r_eq;
                    }
                    if (ok[i]) { t_lo[i] = rad[i] - W_ITER; t_hi[i] = rad[i] + W_ITER; }
                    else { t_lo[i] = rad[i] - W_IN; t_hi[i] = rad[i] + W_OUT; }
                    if (t_lo[i] < 0.5) t_lo[i] = 0.5;
                    if (t_hi[i] > t_max) t_max = t_hi[i];
                }
                if (cx - t_max < 1 || cy - t_max < 1 || cx + t_max > W - 3 || cy + t_max > H - 3) return false;

                // профили яркости вдоль лучей и полярность перепада (тёмный круг на светлом фоне или наоборот)
                double pol_sum = 0;
                for (int i = 0; i < N_RAYS; i++)
                {
                    int n = (int)((t_hi[i] - t_lo[i]) / STEP) + 1;
                    if (n > MAX_SAMPLES) n = MAX_SAMPLES;
                    n_s[i] = n;
                    for (int k = 0; k < n; k++)
                    {
                        double t = t_lo[i] + k * STEP;
                        prof[i, k] = sample(g, cx + cosA[i] * t, cy + sinA[i] * t);
                    }
                    pol_sum += prof[i, n - 1] - prof[i, 0];
                }
                double pol = pol_sum > 0 ? 1.0 : -1.0;

                for (int i = 0; i < N_RAYS; i++)
                {
                    peaks[i] = 0;
                    got[i] = false;
                    int n = n_s[i];
                    if (n < 5) continue;
                    d[0] = 0; d[n - 1] = 0;
                    for (int k = 1; k < n - 1; k++) d[k] = pol * (prof[i, k + 1] - prof[i, k - 1]);
                    int km = 1;
                    for (int k = 2; k < n - 1; k++)
                    {
                        if (d[k] > d[km]) km = k;
                    }
                    double pk = d[km];
                    peaks[i] = pk;
                    if (pk <= 0 || km < 2 || km > n - 3) continue;
                    // границы пика производной
                    int lo = km;
                    while (lo > 1 && km - lo < 8 && d[lo - 1] > 0.1 * pk && d[lo - 1] <= d[lo]) lo--;
                    int hi = km;
                    while (hi < n - 2 && hi - km < 8 && d[hi + 1] > 0.1 * pk && d[hi + 1] <= d[hi]) hi++;
                    // положение перепада = центр тяжести пика производной
                    double sw = 0, swt = 0;
                    for (int k = lo; k <= hi; k++)
                    {
                        double w = d[k] - 0.1 * pk;
                        if (w > 0)
                        {
                            sw += w;
                            swt += w * (t_lo[i] + k * STEP);
                        }
                    }
                    if (sw <= 0) continue;
                    newr[i] = swt / sw;
                    got[i] = true;
                }

                // отбрасываем лучи со слабым перепадом (блик, перекрытие)
                Array.Copy(peaks, peaks_sort, N_RAYS);
                Array.Sort(peaks_sort);
                double med = peaks_sort[N_RAYS / 2];
                for (int i = 0; i < N_RAYS; i++)
                {
                    if (got[i] && peaks[i] < 0.35 * med) got[i] = false;
                }
                // отбрасываем выбросы: радиус сильно отличается от медианы по соседним лучам
                int n_keep = 0;
                for (int i = 0; i < N_RAYS; i++)
                {
                    keep[i] = got[i];
                    if (!got[i]) continue;
                    int nv = 0;
                    for (int j = -2; j <= 2; j++)
                    {
                        int ii = (i + j + N_RAYS) % N_RAYS;
                        if (got[ii]) { v[nv] = newr[ii]; nv++; }
                    }
                    Array.Sort(v, 0, nv);
                    if (Math.Abs(newr[i] - v[nv / 2]) > MAX_OUTLIER) keep[i] = false;
                    if (keep[i]) n_keep++;
                }
                if (n_keep < N_RAYS * 0.6) return false;

                ex = new double[n_keep];
                ey = new double[n_keep];
                int ind = 0;
                for (int i = 0; i < N_RAYS; i++)
                {
                    if (!keep[i]) continue;
                    ex[ind] = cx + cosA[i] * newr[i];
                    ey[ind] = cy + sinA[i] * newr[i];
                    ind++;
                }
                double nx, ny;
                if (!fit_ellipse_centre(ex, ey, out nx, out ny)) return false;
                double shift0 = Math.Sqrt((nx - cx0) * (nx - cx0) + (ny - cy0) * (ny - cy0));
                if (shift0 > Math.Max(1.5, 0.5 * r_eq)) return false;   // уточнение не должно далеко уводить от грубого центра
                double mv = Math.Sqrt((nx - cx) * (nx - cx) + (ny - cy) * (ny - cy));
                for (int i = 0; i < N_RAYS; i++)
                {
                    ok[i] = keep[i];
                    if (keep[i]) rad[i] = newr[i];
                }
                cx = nx;
                cy = ny;
                if (mv < 0.005) break;
            }

            cont.pc = new System.Drawing.PointF((float)cx, (float)cy);
            cont.edge_x = ex;
            cont.edge_y = ey;
            return true;
        }

        /// <summary>
        /// Поправка перспективного смещения центров для упорядоченной сетки (corn изменяется на месте).
        /// </summary>
        /// <returns>количество исправленных точек</returns>
        public static int perspective_correct(System.Drawing.PointF[] corn, ContourCV[] conts, Size pattern_size)
        {
            if (corn == null || conts == null) return 0;
            int n = corn.Length;
            if (n < 9 || n != pattern_size.Width * pattern_size.Height) return 0;

            // точки границы для каждой упорядоченной точки
            var edges = new ContourCV[n];
            int n_edges = 0;
            for (int k = 0; k < n; k++)
            {
                for (int j = 0; j < conts.Length; j++)
                {
                    if (conts[j].edge_x == null) continue;
                    if (Math.Abs(conts[j].pc.X - corn[k].X) < 0.01 && Math.Abs(conts[j].pc.Y - corn[k].Y) < 0.01)
                    {
                        edges[k] = conts[j];
                        n_edges++;
                        break;
                    }
                }
            }
            if (n_edges == 0) return 0;

            var px = new double[n];
            var py = new double[n];
            double mx = 0, my = 0;
            for (int k = 0; k < n; k++) { px[k] = corn[k].X; py[k] = corn[k].Y; mx += px[k]; my += py[k]; }
            mx /= n; my /= n;
            double sc = 0;
            for (int k = 0; k < n; k++) sc += Math.Sqrt((px[k] - mx) * (px[k] - mx) + (py[k] - my) * (py[k] - my));
            sc /= n;

            // сколько точек в строке упорядоченного массива (Width или Height) - выбираем по невязке гомографии
            double[,] Hm = null;
            double best = double.MaxValue;
            var gx = new double[n];
            var gy = new double[n];
            var row_lens = pattern_size.Width == pattern_size.Height
                ? new int[] { pattern_size.Width }
                : new int[] { pattern_size.Width, pattern_size.Height };
            foreach (var n1 in row_lens)
            {
                for (int k = 0; k < n; k++) { gx[k] = k % n1; gy[k] = k / n1; }
                var Hcur = find_homography(gx, gy, px, py);
                if (Hcur == null) continue;
                double s = 0;
                for (int k = 0; k < n; k++)
                {
                    double x, y;
                    apply(Hcur, gx[k], gy[k], out x, out y);
                    s += (x - px[k]) * (x - px[k]) + (y - py[k]) * (y - py[k]);
                }
                double rms = Math.Sqrt(s / n);
                if (rms < best) { best = rms; Hm = Hcur; }
            }
            if (Hm == null || best > 0.03 * sc) return 0;   // сетка не ложится на плоскость - поправку не применяем
            var Hi = inv3(Hm);
            if (Hi == null) return 0;

            int n_corr = 0;
            for (int k = 0; k < n; k++)
            {
                if (edges[k] == null) continue;
                var e_x = edges[k].edge_x;
                var e_y = edges[k].edge_y;
                var us = new double[e_x.Length];
                var vs = new double[e_x.Length];
                for (int i = 0; i < e_x.Length; i++) apply(Hi, e_x[i], e_y[i], out us[i], out vs[i]);
                double u0, v0;
                if (!fit_circle_centre(us, vs, out u0, out v0)) continue;
                double x, y;
                apply(Hm, u0, v0, out x, out y);
                double dx = x - px[k];
                double dy = y - py[k];
                if (double.IsNaN(dx) || double.IsNaN(dy) || Math.Sqrt(dx * dx + dy * dy) > 1.0) continue;
                corn[k] = new System.Drawing.PointF((float)x, (float)y);
                n_corr++;
            }
            return n_corr;
        }

        /// <summary>решение A*x = b методом Гаусса с выбором главного элемента; null если система вырождена</summary>
        static double[] solve_linear(double[,] A, double[] b)
        {
            int n = b.Length;
            A = (double[,])A.Clone();
            b = (double[])b.Clone();
            for (int c = 0; c < n; c++)
            {
                int p = c;
                for (int r = c + 1; r < n; r++)
                {
                    if (Math.Abs(A[r, c]) > Math.Abs(A[p, c])) p = r;
                }
                if (Math.Abs(A[p, c]) < 1e-12) return null;
                if (p != c)
                {
                    for (int k = 0; k < n; k++) { var tmp = A[p, k]; A[p, k] = A[c, k]; A[c, k] = tmp; }
                    var tb = b[p]; b[p] = b[c]; b[c] = tb;
                }
                for (int r = c + 1; r < n; r++)
                {
                    double f = A[r, c] / A[c, c];
                    if (f == 0) continue;
                    for (int k = c; k < n; k++) A[r, k] -= f * A[c, k];
                    b[r] -= f * b[c];
                }
            }
            var x = new double[n];
            for (int r = n - 1; r >= 0; r--)
            {
                double s = b[r];
                for (int k = r + 1; k < n; k++) s -= A[r, k] * x[k];
                x[r] = s / A[r, r];
            }
            return x;
        }

        /// <summary>центр эллипса A*x^2 + B*x*y + C*y^2 + D*x + E*y = 1 по МНК (координаты центрируются и нормируются)</summary>
        static bool fit_ellipse_centre(double[] xs, double[] ys, out double cx, out double cy)
        {
            cx = 0; cy = 0;
            int n = xs.Length;
            if (n < 6) return false;
            double mx = 0, my = 0;
            for (int i = 0; i < n; i++) { mx += xs[i]; my += ys[i]; }
            mx /= n; my /= n;
            double sc = 0;
            for (int i = 0; i < n; i++) sc += Math.Sqrt((xs[i] - mx) * (xs[i] - mx) + (ys[i] - my) * (ys[i] - my));
            sc /= n;
            if (sc < 1e-9) return false;
            var A = new double[5, 5];
            var b = new double[5];
            var row = new double[5];
            for (int i = 0; i < n; i++)
            {
                double x = (xs[i] - mx) / sc;
                double y = (ys[i] - my) / sc;
                row[0] = x * x; row[1] = x * y; row[2] = y * y; row[3] = x; row[4] = y;
                for (int r = 0; r < 5; r++)
                {
                    b[r] += row[r];
                    for (int c = 0; c < 5; c++) A[r, c] += row[r] * row[c];
                }
            }
            var q = solve_linear(A, b);
            if (q == null) return false;
            double den = 4 * q[0] * q[2] - q[1] * q[1];
            if (den <= 1e-12) return false;   // не эллипс
            double ecx = (q[1] * q[4] - 2 * q[2] * q[3]) / den;
            double ecy = (q[1] * q[3] - 2 * q[0] * q[4]) / den;
            cx = mx + ecx * sc;
            cy = my + ecy * sc;
            return !(double.IsNaN(cx) || double.IsNaN(cy) || double.IsInfinity(cx) || double.IsInfinity(cy));
        }

        /// <summary>центр окружности по МНК (алгебраическая подгонка)</summary>
        static bool fit_circle_centre(double[] xs, double[] ys, out double cx, out double cy)
        {
            cx = 0; cy = 0;
            int n = xs.Length;
            if (n < 5) return false;
            double mx = 0, my = 0;
            for (int i = 0; i < n; i++) { mx += xs[i]; my += ys[i]; }
            mx /= n; my /= n;
            var A = new double[3, 3];
            var b = new double[3];
            var row = new double[3];
            for (int i = 0; i < n; i++)
            {
                double x = xs[i] - mx;
                double y = ys[i] - my;
                double z = x * x + y * y;
                row[0] = x; row[1] = y; row[2] = 1;
                for (int r = 0; r < 3; r++)
                {
                    b[r] += row[r] * z;
                    for (int c = 0; c < 3; c++) A[r, c] += row[r] * row[c];
                }
            }
            var q = solve_linear(A, b);
            if (q == null) return false;
            cx = mx + q[0] / 2;
            cy = my + q[1] / 2;
            return true;
        }

        /// <summary>гомография сетка (gx,gy) -> изображение (px,py) по всем точкам, МНК</summary>
        static double[,] find_homography(double[] gx, double[] gy, double[] px, double[] py)
        {
            int n = gx.Length;
            if (n < 4) return null;
            double mx = 0, my = 0;
            for (int i = 0; i < n; i++) { mx += px[i]; my += py[i]; }
            mx /= n; my /= n;
            double sc = 0;
            for (int i = 0; i < n; i++) sc += Math.Sqrt((px[i] - mx) * (px[i] - mx) + (py[i] - my) * (py[i] - my));
            sc /= n;
            if (sc < 1e-9) return null;
            var A = new double[8, 8];
            var b = new double[8];
            var r1 = new double[8];
            var r2 = new double[8];
            for (int i = 0; i < n; i++)
            {
                double X = gx[i], Y = gy[i];
                double x = (px[i] - mx) / sc;
                double y = (py[i] - my) / sc;
                r1[0] = X; r1[1] = Y; r1[2] = 1; r1[3] = 0; r1[4] = 0; r1[5] = 0; r1[6] = -x * X; r1[7] = -x * Y;
                r2[0] = 0; r2[1] = 0; r2[2] = 0; r2[3] = X; r2[4] = Y; r2[5] = 1; r2[6] = -y * X; r2[7] = -y * Y;
                for (int r = 0; r < 8; r++)
                {
                    b[r] += r1[r] * x + r2[r] * y;
                    for (int c = 0; c < 8; c++) A[r, c] += r1[r] * r1[c] + r2[r] * r2[c];
                }
            }
            var h = solve_linear(A, b);
            if (h == null) return null;
            return new double[3, 3]
            {
                { sc * h[0] + mx * h[6], sc * h[1] + mx * h[7], sc * h[2] + mx },
                { sc * h[3] + my * h[6], sc * h[4] + my * h[7], sc * h[5] + my },
                { h[6], h[7], 1.0 }
            };
        }

        static double[,] inv3(double[,] m)
        {
            double a = m[0, 0], b = m[0, 1], c = m[0, 2];
            double d = m[1, 0], e = m[1, 1], f = m[1, 2];
            double g = m[2, 0], h = m[2, 1], i = m[2, 2];
            double det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
            if (Math.Abs(det) < 1e-15) return null;
            return new double[3, 3]
            {
                { (e * i - f * h) / det, (c * h - b * i) / det, (b * f - c * e) / det },
                { (f * g - d * i) / det, (a * i - c * g) / det, (c * d - a * f) / det },
                { (d * h - e * g) / det, (b * g - a * h) / det, (a * e - b * d) / det }
            };
        }

        static void apply(double[,] m, double x, double y, out double xo, out double yo)
        {
            double w = m[2, 0] * x + m[2, 1] * y + m[2, 2];
            xo = (m[0, 0] * x + m[0, 1] * y + m[0, 2]) / w;
            yo = (m[1, 0] * x + m[1, 1] * y + m[1, 2]) / w;
        }
    }

    public static class FindCircles
    {
        static int counter = 0;
        static public Mat sobel_mat(Mat mat, bool simple = false)
        {
            simple = false;
            if (simple)
            {
                var gray_x0 = new Mat();
                var gray_y0 = new Mat();
                CvInvoke.Sobel(mat, gray_x0, DepthType.Cv32F, 1, 0, 3);
                CvInvoke.Sobel(mat, gray_y0, DepthType.Cv32F, 0, 1, 3);
                CvInvoke.ConvertScaleAbs(gray_x0, gray_x0, 1, 0);
                CvInvoke.ConvertScaleAbs(gray_y0, gray_y0, 1, 0);
                return gray_x0 + gray_y0;
            }
            var gray_x = mat.Clone();
            var gray_y = mat.Clone();
            var gray_xn = mat.Clone();
            var gray_yn = mat.Clone();

            var gray_xy_r = mat.Clone();
            var gray_xy_rn = mat.Clone();
            var gray_xy_l = mat.Clone();
            var gray_xy_ln = mat.Clone();

            var med = 10;
            var min = 3;

            var med_xy = 14;
            var min_xy = 5;

            Point anchor = new Point(-1, -1);
            Matrix<float> kernel_x = new Matrix<float>(new float[3, 3] {
                { -min, 0f, min },
                { - med, 0f, med },
                { -min, 0f, min } });
            Matrix<float> kernel_y = new Matrix<float>(new float[3, 3] {
                { min, med, min },
                { 0f, 0f, 0f },
                { -min, -med, -min} });

            Matrix<float> kernel_xn = new Matrix<float>(new float[3, 3] {
                { min, 0f, -min },
                { med, 0f, -med },
                { min, 0f, -min } });

            Matrix<float> kernel_yn = new Matrix<float>(new float[3, 3] {
                { -min, -med, -min },
                { 0f, 0f, 0f },
                { min, med, min} });

            Matrix<float> kernel_xy_r = new Matrix<float>(new float[3, 3] {
                { 0, min_xy, med_xy },
                { -min_xy, 0f, min_xy },
                { -med_xy, -min_xy, 0} });

            Matrix<float> kernel_xy_rn = new Matrix<float>(new float[3, 3] {
                { 0, -min_xy,-med_xy },
                { min_xy, 0f, -min_xy },
                { med_xy, min_xy, 0} });

            Matrix<float> kernel_xy_l = new Matrix<float>(new float[3, 3] {
                {  med_xy, min_xy, 0 },
                { min_xy, 0f, -min_xy },
                { 0, -min_xy,  -med_xy } });

            Matrix<float> kernel_xy_ln = new Matrix<float>(new float[3, 3] {
                {  -med_xy,-min_xy, 0 },
                { -min_xy, 0f, min_xy },
                { 0, min_xy,  med_xy } });
            CvInvoke.Filter2D(mat, gray_yn, kernel_yn, anchor);
            CvInvoke.Filter2D(mat, gray_xn, kernel_xn, anchor);
            CvInvoke.Filter2D(mat, gray_x, kernel_x, anchor);
            CvInvoke.Filter2D(mat, gray_y, kernel_y, anchor);

            CvInvoke.Filter2D(mat, gray_xy_r, kernel_xy_r, anchor);
            CvInvoke.Filter2D(mat, gray_xy_rn, kernel_xy_rn, anchor);
            CvInvoke.Filter2D(mat, gray_xy_l, kernel_xy_l, anchor);
            CvInvoke.Filter2D(mat, gray_xy_ln, kernel_xy_ln, anchor);

            //  CvInvoke.ConvertScaleAbs(gray_x, gray_x, 1, 0);
            //CvInvoke.ConvertScaleAbs(gray_y, gray_y, 1, 0);
            return 0.2 * gray_x + 0.2 * gray_y + 0.2 * gray_xn + 0.2 * gray_yn
                + 0.2 * gray_xy_r + 0.2 * gray_xy_rn + 0.2 * gray_xy_l + 0.2 * gray_xy_ln;

        }

        public static VectorOfPoint find_max_contour(Mat mat)
        {
            VectorOfVectorOfPoint contours = new VectorOfVectorOfPoint();
            Mat hier = new Mat();
            CvInvoke.FindContours(mat, contours, hier, RetrType.Tree, ChainApproxMethod.ChainApproxSimple);
            if (contours.Size == 0) return null;
            var size_m = 0d;
            var int_m = 0;
            for (int i = 0; i < contours.Size; i++)
            {
                var size = CvInvoke.ContourArea(contours[i]);
                if (size > size_m)
                {
                    size_m = size;
                    int_m = i;
                }
            }

            return contours[int_m];
        }
        public static Mat findCircles(Mat mat, ref System.Drawing.PointF[] corn, Size pattern_size, bool order = true)
        {
            int Threashold = 55;// 100;//55
            int blur = 7; //3
            var im_tr = new Mat();
            var orig = new Mat();
            bool debug = false;
            // debug = true;
            /* mat.CopyTo(rec);
             mat.CopyTo(orig);
             var im = rec.ToImage<Gray, byte>();
             var im_blur = im.SmoothGaussian(7);
             var im_sob = sobel(im_blur);
             var im_tr = im_sob.ThresholdBinary(new Gray(85), new Gray(255));*/

            CvInvoke.CvtColor(mat, im_tr, ColorConversion.Bgr2Gray);
            CvInvoke.GaussianBlur(im_tr, im_tr, new Size(blur, blur), 3);
            if (debug)
            {
                CvInvoke.Imshow("gauss", im_tr);
                CvInvoke.WaitKey();
            }
            im_tr = sobel_mat(im_tr);

            //CvInvoke.Laplacian(im_tr, im_tr,DepthType.Default);
            if (debug)
            {
                // CvInvoke.Normalize(im_tr, im_tr);
                CvInvoke.Imshow("sobel_d", im_tr);
                CvInvoke.WaitKey();
            }

            CvInvoke.Threshold(im_tr, im_tr, Threashold, 255, ThresholdType.Binary);
            if (debug)
            {
                CvInvoke.Imshow("im_tr", im_tr);
                CvInvoke.WaitKey();
            }


            VectorOfVectorOfPoint contours = new VectorOfVectorOfPoint();
            Mat hier = new Mat();
            CvInvoke.FindContours(im_tr, contours, hier, RetrType.Tree, ChainApproxMethod.ChainApproxSimple);
            //var conts = sameContours_cv(contours);
            contours = size_filter(contours, 10);
            orig = mat.Clone();
            CvInvoke.DrawContours(orig, contours, -1, new MCvScalar(255, 0, 0), 1, LineType.EightConnected);


            CvInvoke.CvtColor(im_tr, im_tr, ColorConversion.Gray2Bgr);
            CvInvoke.DrawContours(im_tr, contours, -1, new MCvScalar(255, 0, 0), 1, LineType.EightConnected);
            //CvInvoke.WaitKey();

            //CvInvoke.DrawContours(orig, conts, -1, new MCvScalar(0, 255, 0), 2, LineType.EightConnected);
            /*Console.WriteLine("find_circ");
            CvInvoke.Imshow("orig_c", orig);
            CvInvoke.WaitKey();*/
            contours = only_same_centres(contours);
            var conts = sameContours(contours);


            if (conts == null)
            {
                Console.WriteLine("find_circ ret null");
                return im_tr;
            }
            if (conts.Size == 0)
            {
                Console.WriteLine("find_circ conts.Size null");
                return im_tr;
            }
            // 
            conts = filter_same_centres(conts);

            if (conts != null)
            {
                CvInvoke.DrawContours(im_tr, conts, -1, new MCvScalar(0, 255, 0), 2, LineType.EightConnected);
            }

            var cents = findCentres(conts);


            //CvInvoke.DrawContours(im_tr, contours, -1, new MCvScalar(255, 0, 255), 1, LineType.EightConnected);
            //CvInvoke.DrawContours(im_tr, conts_sc, -1, new MCvScalar(255, 0, 255), 1, LineType.EightConnected);

            //CvInvoke.Imshow("bin ", im_tr);

            counter++;

            if (cents == null)
            {
                Console.WriteLine("find_circ ret null");
                return im_tr;
            }


            //prin.t(cents);
            //prin.t("____________");
            orig = UtilOpenCV.drawPointsF(orig, cents, 255, 0, 0);
            if (debug)
            {
                CvInvoke.Imshow("fnd", orig);
                CvInvoke.WaitKey();
            }

            corn = new System.Drawing.PointF[pattern_size.Width * pattern_size.Height];
            //UtilOpenCV.drawLines(orig, cents, 0, 255, 0, 2);
            //


            if (order)
            {
                //orig = UtilOpenCV.drawTours(orig, PointF.toPoint(cents), 255, 0,2);
                //
                //CvInvoke.Imshow("fnd", orig);
                //CvInvoke.WaitKey();
                UtilOpenCV.drawTours(im_tr, PointF.toPoint(cents), 255, 0, 0, 2);
                //return im_tr;
                var ps_ord = orderPoints(cents, pattern_size);
                /*var ps_ord2 = orderPoints_assym(cents, pattern_size);
                orig = UtilOpenCV.drawPoints_2d(orig,PointF.toSystemPoint_ss_2d( ps_ord2),0, 255,  0);
                CvInvoke.Imshow("fnd", orig);
                CvInvoke.WaitKey();*/
                //orig = UtilOpenCV.drawTours(orig, PointF.toPoint(ps_ord), 255, 0, 2);
                //return orig;
                //ps_ord = ps_ord.Reverse().ToArray();
                if (ps_ord != null && ps_ord.Length <= corn.Length)
                {
                    corn = new System.Drawing.PointF[ps_ord.Length];
                    ps_ord.CopyTo(corn, 0);
                    //Console.WriteLine("cents");
                    UtilOpenCV.drawTours(im_tr, PointF.toPoint(ps_ord), 255, 0, 0, 2);
                    UtilOpenCV.drawTours(im_tr, PointF.toPoint(new System.Drawing.PointF[] { ps_ord[0] }), 0, 255, 255, 10);
                    /*UtilOpenCV.drawTours(im_tr, PointF.toPoint(corn), 255, 0, 0, 2);
                    UtilOpenCV.drawLines(im_tr, corn, 0, 0, 255, 2);
                    CvInvoke.Imshow("circ", im_tr);
                    CvInvoke.WaitKey();*/
                }
                else
                {
                    if (ps_ord == null)
                    {
                        Console.WriteLine("ps_ord NULL");
                        return null;
                    }
                }
                //Console.WriteLine(" corn______________________");
                //Console.WriteLine(ps_ord.Length+" "+ corn.Length);
                //prin.t(corn);
                return im_tr;
            }
            else
            {
                if (cents.Length <= corn.Length) cents.CopyTo(corn, 0);

                return orig;
            }
        }

        public static Mat findCircles_v2(Mat mat, ref System.Drawing.PointF[] corn, Size pattern_size, bool order = true)
        {
            var im_tr = new Mat();
            var orig = new Mat();
            bool debug = false;
            if (mat.NumberOfChannels == 3) CvInvoke.CvtColor(mat, im_tr, ColorConversion.Bgr2Gray);
            else im_tr = mat;

            CvInvoke.GaussianBlur(im_tr, im_tr, new Size(9, 9), -1);//9
            CvInvoke.AdaptiveThreshold(im_tr, im_tr, 255, AdaptiveThresholdType.MeanC, ThresholdType.BinaryInv, 9, 9);//9

            VectorOfVectorOfPoint contours = new VectorOfVectorOfPoint();
            Mat hier = new Mat();
            CvInvoke.FindContours(im_tr, contours, hier, RetrType.Ccomp, ChainApproxMethod.ChainApproxSimple);

            var contours_comp = ContourCV.contourCVs(contours);
            ContourCV.comp_cents(ref contours_comp);
            contours_comp = ContourCV.size_filter(contours_comp, 10, 3500);
            contours_comp = ContourCV.figure_filter(contours_comp, 45, 85);
            contours_comp = ContourCV.only_same_centres(contours_comp, 3);
            var contours_comp_filtr = ContourCV.sameContours(contours_comp);
            contours_comp_filtr = ContourCV.filter_same_centres(contours_comp_filtr, 3);

            // orig = mat.Clone();
            //CvInvoke.DrawContours(orig, contours, -1, new MCvScalar(255, 0, 0), 1, LineType.EightConnected);


            CvInvoke.CvtColor(im_tr, im_tr, ColorConversion.Gray2Bgr);
            //CvInvoke.DrawContours(im_tr, contours, -1, new MCvScalar(255, 0, 0), 1, LineType.EightConnected);
            //CvInvoke.WaitKey();

            //CvInvoke.DrawContours(orig, conts, -1, new MCvScalar(0, 255, 0), 2, LineType.EightConnected);
            /*Console.WriteLine("find_circ");
            CvInvoke.Imshow("orig_c", orig);
            CvInvoke.WaitKey();*/
            var conts = ContourCV.get_conts(contours_comp);
            var conts_all = ContourCV.get_conts(contours_comp_filtr);
            var cents = ContourCV.get_centres(contours_comp_filtr);//_filtr
            if (conts_all != null)
            {
                CvInvoke.DrawContours(im_tr, conts_all, -1, new MCvScalar(0, 255, 0), 1, LineType.EightConnected);
                CvInvoke.DrawContours(im_tr, conts, -1, new MCvScalar(255, 0, 0), 1, LineType.EightConnected);
            }




            //CvInvoke.DrawContours(im_tr, contours, -1, new MCvScalar(255, 0, 255), 1, LineType.EightConnected);
            //CvInvoke.DrawContours(im_tr, conts_sc, -1, new MCvScalar(255, 0, 255), 1, LineType.EightConnected);

            //CvInvoke.Imshow("bin ", im_tr);

            counter++;

            if (cents == null)
            {

                Console.WriteLine("find_circ ret null");
                return im_tr;
            }


            //prin.t(cents);
            //prin.t("____________");
            orig = UtilOpenCV.drawPointsF(im_tr, cents, 255, 0, 0);
            if (debug)
            {
                CvInvoke.Imshow("fnd", orig);
                CvInvoke.WaitKey();
            }


            //UtilOpenCV.drawLines(orig, cents, 0, 255, 0, 2);
            //


            if (order)
            {
                corn = new System.Drawing.PointF[pattern_size.Width * pattern_size.Height];
                //orig = UtilOpenCV.drawTours(orig, PointF.toPoint(cents), 255, 0,2);
                //
                //CvInvoke.Imshow("fnd", orig);
                //CvInvoke.WaitKey();
                UtilOpenCV.drawTours(im_tr, PointF.toPoint(cents), 255, 0, 0, 2);
                //return im_tr;
                var ps_ord = orderPoints(cents, pattern_size);
                /*var ps_ord2 = orderPoints_assym(cents, pattern_size);
                orig = UtilOpenCV.drawPoints_2d(orig,PointF.toSystemPoint_ss_2d( ps_ord2),0, 255,  0);
                CvInvoke.Imshow("fnd", orig);
                CvInvoke.WaitKey();*/
                //orig = UtilOpenCV.drawTours(orig, PointF.toPoint(ps_ord), 255, 0, 2);
                //return orig;
                //ps_ord = ps_ord.Reverse().ToArray();
                if (ps_ord != null && ps_ord.Length == corn.Length)
                {
                    corn = new System.Drawing.PointF[ps_ord.Length];
                    ps_ord.CopyTo(corn, 0);
                    //Console.WriteLine("cents");
                    UtilOpenCV.drawTours(im_tr, PointF.toPoint(ps_ord), 255, 0, 0, 2);
                    UtilOpenCV.drawTours(im_tr, PointF.toPoint(new System.Drawing.PointF[] { ps_ord[0] }), 0, 255, 255, 10);
                    /*UtilOpenCV.drawTours(im_tr, PointF.toPoint(corn), 255, 0, 0, 2);
                    UtilOpenCV.drawLines(im_tr, corn, 0, 0, 255, 2);
                    CvInvoke.Imshow("circ", im_tr);
                    CvInvoke.WaitKey();*/
                }
                else
                {
                    if (ps_ord == null)
                    {
                        Console.WriteLine("else ps_ord NULL");
                        return null;
                    }
                }
                //Console.WriteLine(" corn______________________");
                //Console.WriteLine(ps_ord.Length+" "+ corn.Length);
                //prin.t(corn);
                return im_tr;
            }
            else
            {
                corn = cents;
                //if (cents.Length <= corn.Length) cents.CopyTo(corn, 0);

                return orig;
            }
        }


        /// <summary>субпиксельное уточнение центров в findCircles_v3 (false - прежнее поведение: центр масс контура)</summary>
        public static bool subpix_centres = true;

        // ---------- поиск сферических световозвращающих маркеров ----------
        /// <summary>true - маркеры ищутся findMarkers (top-hat + несколько порогов + эллипс по краю); false - прежний порог 40 в findCircles_v3</summary>
        public static bool use_marker_finder = true;
        /// <summary>ядро top-hat, пикс полного кадра: больше диаметра маркера в кадре (сейчас 60-90), но меньше размытых засветок от стекла (~200+)</summary>
        public static int marker_kernel = 150;
        public static int marker_downscale = 4;
        /// <summary>минимальный перепад яркости маркер - фон вокруг (уровни серого после top-hat)</summary>
        public static double marker_min_contrast = 30;
        public static double marker_min_area = 60;
        /// <summary>округлость: fig = 1000*площадь/периметр^2, круг ~80</summary>
        public static double marker_min_fig = 62;
        /// <summary>выпуклость: площадь / площадь выпуклой оболочки</summary>
        public static double marker_min_solidity = 0.92;
        /// <summary>центр принимается, если по краю подтвердилось не меньше этой доли лучей (остальное - перекрытие, дефект)</summary>
        public static double marker_min_edge_frac = 0.5;
        /// <summary>поправка центра шара: центр эллипса на снимке не совпадает с проекцией центра шара (смещение растёт к краю кадра,
        /// ~0.2 пикс на 700 пикс от центра); применяется в NavigSys через CameraCV.sphere_centre_px</summary>
        public static bool marker_sphere_correction = true;
        const int MK_RAYS = 72;

        /// <summary>
        /// Центры сферических маркеров.
        /// 1) top-hat: из размытого кадра вычитается фон (морфологическое открытие на уменьшенном кадре) - остаются только яркие пятна меньше ядра;
        /// 2) для каждого пятна пороги на нескольких уровнях (0.5 плато, 0.5 и 0.7 пика) - маркер, сидящий на засветке, отделяется от неё;
        ///    отбор по площади, округлости, выпуклости и контрасту с кольцом фона вокруг;
        /// 3) центр: на 72 лучах ищется переход через середину между фоном и плато, идя СНАРУЖИ внутрь (тёмные пятна и полосы
        ///    внутри маркера не мешают), по точкам края - эллипс с отбрасыванием выбросов (палец, дефект края).
        /// </summary>
        /// <param name="radii">радиусы найденных маркеров, пикс (для отладки/отрисовки)</param>
        public static System.Drawing.PointF[] findMarkers(Mat mat, out float[] radii)
        {
            System.Drawing.PointF[][] edges;
            return findMarkers(mat, out radii, out edges);
        }

        /// <param name="edges">точки края каждого маркера (после отбрасывания выбросов), пикс - для поправки центра шара</param>
        public static System.Drawing.PointF[] findMarkers(Mat mat, out float[] radii, out System.Drawing.PointF[][] edges)
        {
            var res = new List<System.Drawing.PointF>();
            var rads = new List<float>();
            var edge_list = new List<System.Drawing.PointF[]>();
            radii = new float[0];
            edges = new System.Drawing.PointF[0][];
            if (mat == null || mat.IsEmpty) return res.ToArray();

            var gray = new Mat();
            if (mat.NumberOfChannels == 3) CvInvoke.CvtColor(mat, gray, ColorConversion.Bgr2Gray);
            else mat.CopyTo(gray);
            var b = new Mat();
            CvInvoke.GaussianBlur(gray, b, new Size(5, 5), 0);
            gray.Dispose();

            // фон = открытие (сужение, затем расширение) на уменьшенном кадре
            int ds = Math.Max(1, marker_downscale);
            var small = new Mat();
            CvInvoke.Resize(b, small, new Size(Math.Max(1, b.Width / ds), Math.Max(1, b.Height / ds)), 0, 0, Inter.Area);
            int k = Math.Max(3, marker_kernel / ds) | 1;
            var bg_small = new Mat();
            var anchor = new System.Drawing.Point(-1, -1);
            using (var kernel = new Mat(k, k, DepthType.Cv8U, 1))
            using (var er = new Mat())
            {
                kernel.SetTo(new MCvScalar(1));
                // постоянная граница (default): 255 для минимума и 0 для максимума - край кадра не влияет
                CvInvoke.Erode(small, er, kernel, anchor, 1, default, new MCvScalar(255));
                CvInvoke.Dilate(er, bg_small, kernel, anchor, 1, default, new MCvScalar(0));
            }
            small.Dispose();
            var bg = new Mat();
            CvInvoke.Resize(bg_small, bg, b.Size, 0, 0, Inter.Linear);
            bg_small.Dispose();
            var th = new Mat();
            CvInvoke.Subtract(b, bg, th);   // top-hat: яркое над фоном, остальное 0
            b.Dispose();
            bg.Dispose();

            var thd = th.GetData() as byte[,];
            if (thd == null) { th.Dispose(); return res.ToArray(); }
            int H = thd.GetLength(0), W = thd.GetLength(1);

            var bin = new Mat();
            CvInvoke.Threshold(th, bin, marker_min_contrast / 2, 255, ThresholdType.Binary);
            var conts = new VectorOfVectorOfPoint();
            using (var hier = new Mat()) CvInvoke.FindContours(bin, conts, hier, RetrType.External, ChainApproxMethod.ChainApproxNone);
            bin.Dispose();

            using (var k5 = new Mat(5, 5, DepthType.Cv8U, 1))
            using (var k7 = new Mat(7, 7, DepthType.Cv8U, 1))
            using (var k15 = new Mat(15, 15, DepthType.Cv8U, 1))
            {
                k5.SetTo(new MCvScalar(1)); k7.SetTo(new MCvScalar(1)); k15.SetTo(new MCvScalar(1));
                for (int ci = 0; ci < conts.Size; ci++)
                {
                    var c = conts[ci];
                    if (CvInvoke.ContourArea(c) < marker_min_area) continue;
                    var br = CvInvoke.BoundingRectangle(c);
                    int m = 20;
                    int x0 = Math.Max(0, br.X - m), y0 = Math.Max(0, br.Y - m);
                    int x1 = Math.Min(W, br.Right + m), y1 = Math.Min(H, br.Bottom + m);
                    var rect = new Rectangle(x0, y0, x1 - x0, y1 - y0);
                    Mat roi;
                    using (var sub = new Mat(th, rect)) roi = sub.Clone();

                    // уровни яркости внутри пятна
                    var vals = new List<byte>();
                    using (var mask = new Mat(roi.Size, DepthType.Cv8U, 1))
                    {
                        mask.SetTo(new MCvScalar(0));
                        using (var vc = new VectorOfVectorOfPoint(new[] { shift(c.ToArray(), -x0, -y0) }))
                            CvInvoke.DrawContours(mask, vc, -1, new MCvScalar(255), -1);
                        collect(roi, mask, vals);
                    }
                    if (vals.Count == 0) { roi.Dispose(); continue; }
                    vals.Sort();
                    double peak = pct(vals, 99);
                    if (peak < marker_min_contrast) { roi.Dispose(); continue; }
                    double[] levels = { 0.5 * pct(vals, 75), 0.5 * peak, 0.7 * peak };

                    foreach (var lv in levels)
                    {
                        var rb = new Mat();
                        CvInvoke.Threshold(roi, rb, lv, 255, ThresholdType.Binary);
                        var cc = new VectorOfVectorOfPoint();
                        using (var h2 = new Mat()) CvInvoke.FindContours(rb, cc, h2, RetrType.External, ChainApproxMethod.ChainApproxNone);
                        rb.Dispose();
                        for (int j = 0; j < cc.Size; j++)
                        {
                            var c2 = cc[j];
                            double a2 = CvInvoke.ContourArea(c2);
                            double p2 = CvInvoke.ArcLength(c2, true);
                            if (a2 < marker_min_area || p2 <= 0) continue;
                            double fig = 1000 * a2 / (p2 * p2);
                            if (fig < marker_min_fig) continue;
                            using (var hull = new VectorOfPoint())
                            {
                                CvInvoke.ConvexHull(c2, hull);
                                double ah = CvInvoke.ContourArea(hull);
                                if (ah <= 0 || a2 / ah < marker_min_solidity) continue;
                            }
                            var M = CvInvoke.Moments(c2);
                            if (M.M00 <= 0) continue;
                            double cx = M.M10 / M.M00 + x0, cy = M.M01 / M.M00 + y0;
                            double r0 = Math.Sqrt(a2 / Math.PI);
                            bool dup = false;
                            for (int q = 0; q < res.Count; q++)
                                if (Math.Sqrt((res[q].X - cx) * (res[q].X - cx) + (res[q].Y - cy) * (res[q].Y - cy)) < Math.Max(r0, rads[q]) * 0.7) { dup = true; break; }
                            if (dup) continue;

                            // плато (внутри, с отступом от края) и фон (кольцо снаружи)
                            double plateau, bgl;
                            using (var m2 = new Mat(roi.Size, DepthType.Cv8U, 1))
                            using (var inner = new Mat())
                            using (var d7 = new Mat())
                            using (var d15 = new Mat())
                            using (var ring = new Mat())
                            {
                                m2.SetTo(new MCvScalar(0));
                                using (var vc = new VectorOfVectorOfPoint(new[] { c2.ToArray() })) CvInvoke.DrawContours(m2, vc, -1, new MCvScalar(255), -1);
                                CvInvoke.Erode(m2, inner, k5, anchor, 1, default, new MCvScalar(0));
                                CvInvoke.Dilate(m2, d7, k7, anchor, 1, default, new MCvScalar(0));
                                CvInvoke.Dilate(m2, d15, k15, anchor, 1, default, new MCvScalar(0));
                                CvInvoke.Subtract(d15, d7, ring);
                                var vi = new List<byte>(); collect(roi, inner, vi);
                                var vr = new List<byte>(); collect(roi, ring, vr);
                                if (vi.Count == 0 || vr.Count == 0) continue;
                                vi.Sort(); vr.Sort();
                                plateau = pct(vi, 60);
                                bgl = pct(vr, 50);
                            }
                            if (plateau - bgl < marker_min_contrast) continue;

                            double fx, fy, fr;
                            System.Drawing.PointF[] edge;
                            if (!marker_edge_fit(thd, cx, cy, r0, 0.5 * (plateau + bgl), out fx, out fy, out fr, out edge)) continue;
                            res.Add(new System.Drawing.PointF((float)fx, (float)fy));
                            rads.Add((float)fr);
                            edge_list.Add(edge);
                        }
                        cc.Dispose();
                    }
                    roi.Dispose();
                }
            }
            conts.Dispose();
            th.Dispose();
            radii = rads.ToArray();
            edges = edge_list.ToArray();
            return res.ToArray();
        }

        public static System.Drawing.PointF[] findMarkers(Mat mat)
        {
            float[] r;
            return findMarkers(mat, out r);
        }

        /// <summary>отрисовка найденных маркеров поверх кадра (окружность радиуса и крест в центре)</summary>
        public static Mat drawMarkers(Mat mat, System.Drawing.PointF[] ps, float[] radii)
        {
            var im = new Mat();
            if (mat.NumberOfChannels == 1) CvInvoke.CvtColor(mat, im, ColorConversion.Gray2Bgr);
            else mat.CopyTo(im);
            if (ps == null) return im;
            for (int i = 0; i < ps.Length; i++)
            {
                var p = new System.Drawing.Point((int)Math.Round(ps[i].X), (int)Math.Round(ps[i].Y));
                int r = radii != null && i < radii.Length ? (int)Math.Round(radii[i]) : 10;
                CvInvoke.Circle(im, p, r, new MCvScalar(0, 255, 0), 1);
                CvInvoke.Line(im, new System.Drawing.Point(p.X - 6, p.Y), new System.Drawing.Point(p.X + 6, p.Y), new MCvScalar(0, 0, 255), 1);
                CvInvoke.Line(im, new System.Drawing.Point(p.X, p.Y - 6), new System.Drawing.Point(p.X, p.Y + 6), new MCvScalar(0, 0, 255), 1);
            }
            return im;
        }

        static System.Drawing.Point[] shift(System.Drawing.Point[] ps, int dx, int dy)
        {
            var r = new System.Drawing.Point[ps.Length];
            for (int i = 0; i < ps.Length; i++) r[i] = new System.Drawing.Point(ps[i].X + dx, ps[i].Y + dy);
            return r;
        }

        /// <summary>значения roi под маской (mask != 0)</summary>
        static void collect(Mat roi, Mat mask, List<byte> dst)
        {
            var r = roi.GetData() as byte[,];
            var mk = mask.GetData() as byte[,];
            if (r == null || mk == null) return;
            int h = r.GetLength(0), w = r.GetLength(1);
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++)
                    if (mk[y, x] != 0) dst.Add(r[y, x]);
        }

        /// <summary>процентиль отсортированного списка</summary>
        static double pct(List<byte> sorted, double p)
        {
            if (sorted.Count == 0) return 0;
            int i = (int)Math.Round((sorted.Count - 1) * p / 100.0);
            return sorted[Math.Max(0, Math.Min(sorted.Count - 1, i))];
        }

        static double sample_bl(byte[,] g, double x, double y)
        {
            int h = g.GetLength(0), w = g.GetLength(1);
            if (x < 0) x = 0; if (y < 0) y = 0;
            if (x > w - 1.001) x = w - 1.001; if (y > h - 1.001) y = h - 1.001;
            int x0 = (int)x, y0 = (int)y;
            double fx = x - x0, fy = y - y0;
            return (g[y0, x0] * (1 - fx) + g[y0, x0 + 1] * fx) * (1 - fy) + (g[y0 + 1, x0] * (1 - fx) + g[y0 + 1, x0 + 1] * fx) * fy;
        }

        /// <summary>
        /// Край маркера на лучах (переход через level снаружи внутрь) и эллипс по точкам края с отбрасыванием выбросов.
        /// false - край подтвердился меньше чем на marker_min_edge_frac лучей.
        /// </summary>
        static bool marker_edge_fit(byte[,] g, double cx, double cy, double r0, double level, out double ox, out double oy, out double orad, out System.Drawing.PointF[] edge)
        {
            ox = cx; oy = cy; orad = r0;
            edge = null;
            var ex = new List<double>();
            var ey = new List<double>();
            bool ok = false;
            for (int it = 0; it < 4; it++)
            {
                ex.Clear(); ey.Clear();
                for (int i = 0; i < MK_RAYS; i++)
                {
                    double ca = Math.Cos(2 * Math.PI * i / MK_RAYS), sa = Math.Sin(2 * Math.PI * i / MK_RAYS);
                    double t_out = r0 + 6, t_in = Math.Max(0.5, r0 - 8);
                    double prev_t = t_out, prev_v = sample_bl(g, cx + ca * t_out, cy + sa * t_out);
                    if (prev_v >= level) continue;   // снаружи уже ярко - соседний маркер или засветка
                    for (double t = t_out - 0.25; t >= t_in; t -= 0.25)
                    {
                        double v = sample_bl(g, cx + ca * t, cy + sa * t);
                        if (v >= level)
                        {
                            double f = (level - prev_v) / (v - prev_v + 1e-9);
                            double tt = prev_t + (t - prev_t) * f;
                            ex.Add(cx + ca * tt);
                            ey.Add(cy + sa * tt);
                            break;
                        }
                        prev_t = t; prev_v = v;
                    }
                }
                if (ex.Count < marker_min_edge_frac * MK_RAYS) return false;

                var sel = new bool[ex.Count];
                for (int i = 0; i < sel.Length; i++) sel[i] = true;
                double ecx = 0, ecy = 0, A = 0, B = 0;
                int n_sel = ex.Count;
                for (int rep = 0; rep < 4; rep++)
                {
                    if (n_sel < 12) return false;
                    var pts = new System.Drawing.PointF[n_sel];
                    int q = 0;
                    for (int i = 0; i < ex.Count; i++) if (sel[i]) pts[q++] = new System.Drawing.PointF((float)ex[i], (float)ey[i]);
                    RotatedRect e;
                    using (var vp = new VectorOfPointF(pts)) e = CvInvoke.FitEllipse(vp);
                    ecx = e.Center.X; ecy = e.Center.Y; A = e.Size.Width; B = e.Size.Height;
                    if (A <= 0 || B <= 0) return false;
                    double phi = e.Angle * Math.PI / 180, cp = Math.Cos(phi), sp = Math.Sin(phi);
                    var dev = new double[ex.Count];
                    var dsel = new List<double>();
                    for (int i = 0; i < ex.Count; i++)
                    {
                        double dx = ex[i] - ecx, dy = ey[i] - ecy;
                        double u = (dx * cp + dy * sp) / (A / 2), v = (-dx * sp + dy * cp) / (B / 2);
                        dev[i] = Math.Abs(Math.Sqrt(u * u + v * v) - 1) * (A + B) / 4;
                        if (sel[i]) dsel.Add(dev[i]);
                    }
                    dsel.Sort();
                    double lim = Math.Max(0.5, 3 * dsel[dsel.Count / 2]);
                    n_sel = 0;
                    for (int i = 0; i < ex.Count; i++) { sel[i] = dev[i] < lim; if (sel[i]) n_sel++; }
                }
                if (n_sel < marker_min_edge_frac * MK_RAYS) return false;   // слишком много края закрыто или искажено
                var eg = new System.Drawing.PointF[n_sel];
                int qe = 0;
                for (int i = 0; i < ex.Count; i++) if (sel[i]) eg[qe++] = new System.Drawing.PointF((float)ex[i], (float)ey[i]);
                edge = eg;
                double moved = Math.Sqrt((ecx - cx) * (ecx - cx) + (ecy - cy) * (ecy - cy));
                cx = ecx; cy = ecy; r0 = (A + B) / 4;
                ok = true;
                if (moved < 0.01) break;
            }
            ox = cx; oy = cy; orad = r0;
            return ok;
        }

        // ---------- black-hat для поиска тёмных кругов шаблона ----------
        /// <summary>true - круги шаблона ищутся через black-hat (устойчиво к неравномерной подсветке и бликам); false - прежний адаптивный порог</summary>
        public static bool use_blackhat = true;
        /// <summary>размер ядра black-hat в пикселях полного кадра: больше диаметра круга в кадре, лучше в 1.5-2.5 раза</summary>
        public static int blackhat_kernel = 120;
        /// <summary>во сколько раз уменьшается кадр при оценке фона (фон гладкий, так намного быстрее)</summary>
        public static int blackhat_downscale = 4;
        /// <summary>порог = blackhat_otsu_k * порог Оцу, но не меньше blackhat_min_thresh; k меньше 1 - чтобы не терять бледные круги в блике</summary>
        public static double blackhat_otsu_k = 0.5;
        public static double blackhat_min_thresh = 8;
        /// <summary>площадь пятна круга, пикс</summary>
        public static double blackhat_min_area = 30;
        public static double blackhat_max_area = 20000;
        /// <summary>минимальная округлость пятна: fig = 1000*площадь/периметр^2, у круга ~80, у эллипса 2.5:1 ~60</summary>
        public static double blackhat_min_fig = 40;
        /// <summary>порог black-hat последнего кадра в этом потоке (для отладки)</summary>
        [ThreadStatic] public static double last_blackhat_thresh;

        /// <summary>
        /// Black-hat: фон (морфологическое закрытие - тёмные пятна меньше ядра заливаются окружающим светлым) минус изображение.
        /// Тёмные круги становятся яркими пятнами на почти нулевом фоне, плавные перепады освещённости и блики шире ядра вычитаются.
        /// Возвращает бинарное изображение: круги = 255.
        /// </summary>
        public static Mat blackhat_binary(Mat gray_blur)
        {
            int ds = Math.Max(1, blackhat_downscale);
            var small = new Mat();
            if (ds > 1) CvInvoke.Resize(gray_blur, small, new Size(Math.Max(1, gray_blur.Width / ds), Math.Max(1, gray_blur.Height / ds)), 0, 0, Inter.Area);
            else gray_blur.CopyTo(small);

            int k = Math.Max(3, blackhat_kernel / ds) | 1;
            var bg_small = new Mat();
            using (var kernel = new Mat(k, k, DepthType.Cv8U, 1))
            {
                kernel.SetTo(new MCvScalar(1));
                var anchor = new System.Drawing.Point(-1, -1);
                var dil = new Mat();
                // закрытие = расширение, затем сужение; постоянная граница (default): 0 для максимума и 255 для минимума - край кадра не влияет
                CvInvoke.Dilate(small, dil, kernel, anchor, 1, default, new MCvScalar(0));
                CvInvoke.Erode(dil, bg_small, kernel, anchor, 1, default, new MCvScalar(255));
                dil.Dispose();
            }
            small.Dispose();

            var bg = new Mat();
            if (ds > 1) CvInvoke.Resize(bg_small, bg, gray_blur.Size, 0, 0, Inter.Linear);
            else bg_small.CopyTo(bg);
            bg_small.Dispose();

            var bh = new Mat();
            CvInvoke.Subtract(bg, gray_blur, bh);   // с насыщением: где кадр светлее фона - 0
            bg.Dispose();

            var bin = new Mat();
            double t_otsu = CvInvoke.Threshold(bh, bin, 0, 255, ThresholdType.Binary | ThresholdType.Otsu);
            double t = Math.Max(blackhat_min_thresh, blackhat_otsu_k * t_otsu);
            CvInvoke.Threshold(bh, bin, t, 255, ThresholdType.Binary);
            last_blackhat_thresh = t;
            bh.Dispose();
            return bin;
        }
        /// <summary>если orderPoints не упорядочил сетку - упорядочить через гомографию (orderPoints_hom)</summary>
        public static bool order_by_homography = true;
        /// <summary>true - сначала orderPoints_hom, прежний orderPoints только если он не справился; false - наоборот</summary>
        public static bool order_hom_first = true;
        /// <summary>число кругов, найденных последним вызовом findCircles_v3 в этом потоке (для вывода на экран)</summary>
        [ThreadStatic] public static int last_cents_count;
        /// <summary>как упорядочена сетка последним вызовом findCircles_v3 в этом потоке: lines, homography, order failed, no circles</summary>
        [ThreadStatic] public static string? last_order_status;

        /// <summary>
        /// Упорядочивание сетки кругов через гомографию - запасной вариант к orderPoints.
        /// Углы сетки - четырёхугольник наибольшей площади из вершин выпуклой оболочки точек.
        /// По углам строится гомография изображение -> координаты сетки, затем она уточняется МНК по всем точкам,
        /// и каждая точка округляется до ближайшего узла. Перспектива и умеренная дисторсия не мешают.
        /// Порядок результата тот же, что у orderPoints: Height строк по Width точек, нулевой угол - как в arr_zero_to_up.
        /// null - точек не Width*Height или их не удалось однозначно разложить по узлам.
        /// </summary>
        static System.Drawing.PointF[] orderPoints_hom(System.Drawing.PointF[] ps, Size size_patt)
        {
            int W = size_patt.Width, H = size_patt.Height, n = W * H;
            if (ps == null || ps.Length != n || n < 4) return null;

            var hv = convexHullInds(ps);
            if (hv.Length < 4) return null;
            // углы: 4 вершины оболочки (в порядке обхода) с наибольшей площадью четырёхугольника
            int[] quad = null;
            double best_area = -1;
            for (int a = 0; a < hv.Length; a++)
                for (int b = a + 1; b < hv.Length; b++)
                    for (int c = b + 1; c < hv.Length; c++)
                        for (int d = c + 1; d < hv.Length; d++)
                        {
                            double ar = quadArea(ps[hv[a]], ps[hv[b]], ps[hv[c]], ps[hv[d]]);
                            if (ar > best_area) { best_area = ar; quad = new int[] { hv[a], hv[b], hv[c], hv[d] }; }
                        }
            if (quad == null || best_area <= 0) return null;

            // нормировка координат изображения - для устойчивости МНК
            double mx = 0, my = 0;
            foreach (var p in ps) { mx += p.X; my += p.Y; }
            mx /= n; my /= n;
            double sc = 0;
            foreach (var p in ps) sc += Math.Sqrt((p.X - mx) * (p.X - mx) + (p.Y - my) * (p.Y - my));
            sc /= n;
            if (sc <= 0) return null;
            var sx = new double[n];
            var sy = new double[n];
            for (int i = 0; i < n; i++) { sx[i] = (ps[i].X - mx) / sc; sy[i] = (ps[i].Y - my) / sc; }

            int[,] best_grid = null;
            double best_res = double.MaxValue;
            // первая сторона четырёхугольника - вдоль Width или вдоль Height
            foreach (bool along_w in new[] { true, false })
            {
                int A = along_w ? W : H, B = along_w ? H : W;
                var tu = new double[n];
                var tv = new double[n];
                int[] cu = { 0, A - 1, A - 1, 0 };
                int[] cv = { 0, 0, B - 1, B - 1 };
                for (int k = 0; k < 4; k++) { tu[quad[k]] = cu[k]; tv[quad[k]] = cv[k]; }
                var h = homographyLS(sx, sy, tu, tv, quad);

                var ru = new int[n];
                var rv = new int[n];
                double max_res = 0;
                for (int it = 0; it < 5 && h != null; it++)
                {
                    var ok = new List<int>();
                    for (int i = 0; i < n; i++)
                    {
                        double u, v;
                        applyHom(h, sx[i], sy[i], out u, out v);
                        int iu = (int)Math.Floor(u + 0.5), iv = (int)Math.Floor(v + 0.5);
                        double res = Math.Max(Math.Abs(u - iu), Math.Abs(v - iv));
                        if (res < 0.3 && iu >= 0 && iu < A && iv >= 0 && iv < B)
                        {
                            ok.Add(i);
                            tu[i] = iu;
                            tv[i] = iv;
                        }
                    }
                    if (ok.Count < 8) { h = null; break; }
                    h = homographyLS(sx, sy, tu, tv, ok.ToArray());
                }
                if (h == null) continue;

                // окончательная раскладка: все точки в пределах сетки, каждый узел ровно один раз
                var used = new bool[A, B];
                bool good = true;
                max_res = 0;
                for (int i = 0; i < n && good; i++)
                {
                    double u, v;
                    applyHom(h, sx[i], sy[i], out u, out v);
                    ru[i] = (int)Math.Floor(u + 0.5);
                    rv[i] = (int)Math.Floor(v + 0.5);
                    max_res = Math.Max(max_res, Math.Max(Math.Abs(u - ru[i]), Math.Abs(v - rv[i])));
                    if (ru[i] < 0 || ru[i] >= A || rv[i] < 0 || rv[i] >= B || used[ru[i], rv[i]]) good = false;
                    else used[ru[i], rv[i]] = true;
                }
                if (!good || max_res > 0.4 || max_res >= best_res) continue;

                best_res = max_res;
                best_grid = new int[H, W];
                for (int i = 0; i < n; i++)
                {
                    if (along_w) best_grid[rv[i], ru[i]] = i;
                    else best_grid[ru[i], rv[i]] = i;
                }
            }
            if (best_grid == null) return null;

            var arr = new System.Drawing.PointF[H, W];
            for (int r = 0; r < H; r++)
                for (int c = 0; c < W; c++)
                    arr[r, c] = ps[best_grid[r, c]];
            arr = arr_zero_to_up(arr);
            if (arr == null) return null;
            return unif_points(arr);
        }

        /// <summary>индексы вершин выпуклой оболочки в порядке обхода (монотонная цепь, точки на сторонах не включаются)</summary>
        static int[] convexHullInds(System.Drawing.PointF[] ps)
        {
            var idx = Enumerable.Range(0, ps.Length).OrderBy(i => ps[i].X).ThenBy(i => ps[i].Y).ToArray();
            Func<int, int, int, double> cross = (o, a, b) =>
                (double)(ps[a].X - ps[o].X) * (ps[b].Y - ps[o].Y) - (double)(ps[a].Y - ps[o].Y) * (ps[b].X - ps[o].X);
            var lo = new List<int>();
            foreach (var i in idx)
            {
                while (lo.Count >= 2 && cross(lo[lo.Count - 2], lo[lo.Count - 1], i) <= 0) lo.RemoveAt(lo.Count - 1);
                lo.Add(i);
            }
            var up = new List<int>();
            for (int k = idx.Length - 1; k >= 0; k--)
            {
                int i = idx[k];
                while (up.Count >= 2 && cross(up[up.Count - 2], up[up.Count - 1], i) <= 0) up.RemoveAt(up.Count - 1);
                up.Add(i);
            }
            if (lo.Count > 0) lo.RemoveAt(lo.Count - 1);
            if (up.Count > 0) up.RemoveAt(up.Count - 1);
            lo.AddRange(up);
            return lo.ToArray();
        }

        static double quadArea(System.Drawing.PointF a, System.Drawing.PointF b, System.Drawing.PointF c, System.Drawing.PointF d)
        {
            var q = new[] { a, b, c, d };
            double s = 0;
            for (int k = 0; k < 4; k++)
            {
                var p1 = q[k];
                var p2 = q[(k + 1) % 4];
                s += (double)p1.X * p2.Y - (double)p2.X * p1.Y;
            }
            return Math.Abs(s) / 2;
        }

        /// <summary>гомография (h33 = 1) по МНК для точек use: (sx, sy) -> (tu, tv); null - система вырождена</summary>
        static double[] homographyLS(double[] sx, double[] sy, double[] tu, double[] tv, int[] use)
        {
            var M = new double[8, 9];   // нормальные уравнения с правой частью в столбце 8
            var r = new double[9];
            foreach (var i in use)
            {
                double x = sx[i], y = sy[i], u = tu[i], v = tv[i];
                r[0] = x; r[1] = y; r[2] = 1; r[3] = 0; r[4] = 0; r[5] = 0; r[6] = -u * x; r[7] = -u * y; r[8] = u;
                for (int a = 0; a < 8; a++) for (int b = 0; b < 9; b++) M[a, b] += r[a] * r[b];
                r[0] = 0; r[1] = 0; r[2] = 0; r[3] = x; r[4] = y; r[5] = 1; r[6] = -v * x; r[7] = -v * y; r[8] = v;
                for (int a = 0; a < 8; a++) for (int b = 0; b < 9; b++) M[a, b] += r[a] * r[b];
            }
            // метод Гаусса с выбором главного элемента
            for (int col = 0; col < 8; col++)
            {
                int piv = col;
                for (int row = col + 1; row < 8; row++) if (Math.Abs(M[row, col]) > Math.Abs(M[piv, col])) piv = row;
                if (Math.Abs(M[piv, col]) < 1e-12) return null;
                if (piv != col) for (int b = 0; b < 9; b++) { var t = M[col, b]; M[col, b] = M[piv, b]; M[piv, b] = t; }
                for (int row = 0; row < 8; row++)
                {
                    if (row == col) continue;
                    double f = M[row, col] / M[col, col];
                    if (f == 0) continue;
                    for (int b = col; b < 9; b++) M[row, b] -= f * M[col, b];
                }
            }
            var h = new double[9];
            for (int a = 0; a < 8; a++) h[a] = M[a, 8] / M[a, a];
            h[8] = 1;
            return h;
        }

        static void applyHom(double[] h, double x, double y, out double u, out double v)
        {
            double d = h[6] * x + h[7] * y + h[8];
            u = (h[0] * x + h[1] * y + h[2]) / d;
            v = (h[3] * x + h[4] * y + h[5]) / d;
        }
        /// <summary>поправка перспективного смещения центров для упорядоченной сетки в findCircles_v3</summary>
        public static bool persp_correction = true;

        public static Mat findCircles_v3(Mat mat, ref System.Drawing.PointF[] corn, Size pattern_size, bool order = true, bool find_cont = true)
        {
            var im_tr = new Mat();
            var orig = new Mat();
            bool debug = false;
            // исходное серое изображение сохраняется для субпиксельного уточнения, входной mat не изменяется
            var gray = new Mat();
            if (mat.NumberOfChannels == 3) CvInvoke.CvtColor(mat, gray, ColorConversion.Bgr2Gray);
            else gray = mat.Clone();



            CvInvoke.GaussianBlur(gray, im_tr, new Size(9, 9), -1);
            // black-hat - только для шаблона (find_cont); маркеры (find_cont = false) ищутся как раньше
            bool bh_mode = find_cont && use_blackhat;
            if (bh_mode)
            {
                var bin = blackhat_binary(im_tr);
                im_tr.Dispose();
                im_tr = bin;
            }
            else if (find_cont)
            {
                CvInvoke.AdaptiveThreshold(im_tr, im_tr, 255, AdaptiveThresholdType.MeanC, ThresholdType.BinaryInv, 29, 5);
            }
            else
            {
                CvInvoke.Threshold(im_tr, im_tr, 40, 255, ThresholdType.Binary);
            }


            //CvInvoke.Threshold(im_tr, im_tr,30,255,ThresholdType.BinaryInv);

            VectorOfVectorOfPoint contours = new VectorOfVectorOfPoint();
            Mat hier = new Mat();
            // black-hat даёт сплошные пятна: нужны только внешние контуры (дырка от блика внутри круга не мешает)
            CvInvoke.FindContours(im_tr, contours, hier, bh_mode ? RetrType.External : RetrType.Ccomp, ChainApproxMethod.ChainApproxSimple);

            var contours_comp = ContourCV.contourCVs(contours);
            ContourCV.comp_cents_lite(ref contours_comp);

            if (bh_mode) contours_comp = ContourCV.size_filter(contours_comp, blackhat_min_area, blackhat_max_area);
            else contours_comp = ContourCV.size_filter(contours_comp, 20, 4500);

            if (find_cont)
            {
                // адаптивный порог даёт кольца (пары контуров с общим центром), black-hat - сплошные пятна: отсев по округлости
                if (bh_mode) contours_comp = ContourCV.figure_filter(contours_comp, blackhat_min_fig, double.MaxValue);
                else contours_comp = ContourCV.only_same_centres_v2(contours_comp, 3);
                contours_comp = ContourCV.filter_pattern_ps(contours_comp, pattern_size.Width * pattern_size.Height);
            }


            // грубые центры (центр масс пиксельного контура) -> субпиксельные (эллипс по точкам перепада яркости)
            if (subpix_centres) SubPixCircle.refine(gray, contours_comp);
            gray.Dispose();


            CvInvoke.CvtColor(im_tr, im_tr, ColorConversion.Gray2Bgr);
            var conts = ContourCV.get_conts(contours_comp);

            var cents = ContourCV.get_centres(contours_comp);//_filtr
            last_cents_count = cents == null ? 0 : cents.Length;
            last_order_status = cents == null ? "no circles" : "";


            if (conts != null)
            {
                CvInvoke.DrawContours(im_tr, conts, -1, new MCvScalar(255, 0, 0), 1, LineType.EightConnected);
            }


            //counter++;

            if (cents == null)
            {

                // Console.WriteLine("find_circ ret null");
                return im_tr;
            }


            //prin.t(cents);
            //prin.t("____________");
            orig = UtilOpenCV.drawPointsF(im_tr, cents, 255, 0, 0, 1, true);
            if (debug)
            {
                CvInvoke.Imshow("fnd", orig);
                CvInvoke.WaitKey();
            }
            if (order)
            {
                corn = new System.Drawing.PointF[pattern_size.Width * pattern_size.Height];
                UtilOpenCV.drawTours(im_tr, PointF.toPoint(cents), 255, 0, 0, 2);
                System.Drawing.PointF[] ps_ord = null;
                last_order_status = "order failed";
                // сначала упорядочивание через гомографию (устойчиво к перспективе и дисторсии), прежний orderPoints - запасной;
                // порядок точек у обоих одинаковый
                if (order_by_homography && order_hom_first)
                {
                    ps_ord = orderPoints_hom(cents, pattern_size);
                    if (ps_ord != null && ps_ord.Length == corn.Length) last_order_status = "homography";
                    else ps_ord = null;
                }
                if (ps_ord == null)
                {
                    try { ps_ord = orderPoints(cents, pattern_size); }
                    catch (Exception ex) { Console.WriteLine("orderPoints: " + ex.Message); ps_ord = null; }
                    if (ps_ord != null && ps_ord.Length == corn.Length) last_order_status = "lines";
                    else ps_ord = null;
                }
                if (ps_ord == null && order_by_homography && !order_hom_first)
                {
                    ps_ord = orderPoints_hom(cents, pattern_size);
                    if (ps_ord != null && ps_ord.Length == corn.Length) last_order_status = "homography";
                    else ps_ord = null;
                }
                if (ps_ord != null && ps_ord.Length == corn.Length)
                {
                    corn = new System.Drawing.PointF[ps_ord.Length];
                    ps_ord.CopyTo(corn, 0);
                    if (subpix_centres && persp_correction) SubPixCircle.perspective_correct(corn, contours_comp, pattern_size);
                    UtilOpenCV.drawTours(im_tr, PointF.toPoint(ps_ord), 255, 0, 0, 2);
                    UtilOpenCV.drawTours(im_tr, PointF.toPoint(new System.Drawing.PointF[] { ps_ord[0] }), 0, 255, 255, 10);
                }
                else
                {
                    if (ps_ord == null)
                    {
                        Console.WriteLine("else ps_ord NULL");
                        return im_tr;
                    }
                }
                return im_tr;
            }
            else
            {
                corn = cents;
                //if (cents.Length <= corn.Length) cents.CopyTo(corn, 0);

                return orig;
            }

        }

        public static Mat findCircles_v4(Mat mat, ref System.Drawing.PointF[] corn, Size pattern_size, bool order = true)
        {
            var im_tr = new Mat();
            var orig = new Mat();
            bool debug = false;
            if (mat.NumberOfChannels == 3) CvInvoke.CvtColor(mat, im_tr, ColorConversion.Bgr2Gray);
            else im_tr = mat;

            CvInvoke.GaussianBlur(im_tr, im_tr, new Size(7, 7), -1);
            CvInvoke.Threshold(im_tr, im_tr, 60, 255, ThresholdType.Binary);

            VectorOfVectorOfPoint contours = new VectorOfVectorOfPoint();
            Mat hier = new Mat();
            CvInvoke.FindContours(im_tr, contours, hier, RetrType.Ccomp, ChainApproxMethod.ChainApproxSimple);

            var contours_comp = ContourCV.contourCVs(contours);
            ContourCV.comp_cents_lite(ref contours_comp);

            contours_comp = ContourCV.size_filter(contours_comp, 100, 1500);
            //contours_comp = ContourCV.only_same_centres_v2(contours_comp, 3);

            CvInvoke.CvtColor(im_tr, im_tr, ColorConversion.Gray2Bgr);
            var conts = ContourCV.get_conts(contours_comp);

            var cents = ContourCV.get_centres(contours_comp);//_filtr
            if (conts != null)
            {
                CvInvoke.DrawContours(im_tr, conts, -1, new MCvScalar(255, 0, 0), 1, LineType.EightConnected);
            }


            //counter++;

            if (cents == null)
            {

                // Console.WriteLine("find_circ ret null");
                return im_tr;
            }


            //prin.t(cents);
            //prin.t("____________");
            orig = UtilOpenCV.drawPointsF(im_tr, cents, 255, 0, 0, 1, true);
            if (debug)
            {
                CvInvoke.Imshow("fnd", orig);
                CvInvoke.WaitKey();
            }
            corn = cents;
            return orig;

        }
        static public VectorOfVectorOfPoint filter_same_centres(VectorOfVectorOfPoint contours, double dist_same = 10)
        {
            var filtr_conts = new VectorOfVectorOfPoint();
            filtr_conts.Push(contours[0]);
            for (int i = 1; i < contours.Size; i++)
            {
                bool same_place = false;
                for (int j = 0; j < filtr_conts.Size; j++)
                {
                    if (distContours(contours[i], filtr_conts[j]) < dist_same)
                    {
                        same_place = true;
                    }
                }
                if (!same_place)
                {
                    filtr_conts.Push(contours[i]);
                }
            }
            return filtr_conts;
        }

        static public VectorOfVectorOfPoint only_same_centres(VectorOfVectorOfPoint contours)
        {
            var filtr_conts = new VectorOfVectorOfPoint();
            for (int i = 0; i < contours.Size; i++)
            {

                bool same_place = false;
                for (int j = 0; j < contours.Size; j++)
                {
                    if (i != j)
                        if (distContours(contours[i], contours[j]) < 3)
                            same_place = true;

                }
                if (same_place)
                {
                    filtr_conts.Push(contours[i]);
                }
            }
            return filtr_conts;
        }

        static public VectorOfVectorOfPoint only_same_centres_illum(VectorOfVectorOfPoint contours, double same_dist = 3)
        {
            var filtr_conts = new VectorOfVectorOfPoint();
            for (int i = 0; i < contours.Size; i++)
            {

                bool same_place = false;
                for (int j = 0; j < contours.Size; j++)
                {
                    if (i != j)
                        if (distContours(contours[i], contours[j]) < same_dist && CvInvoke.ContourArea(contours[i]) < CvInvoke.ContourArea(contours[j]))
                        {

                            same_place = true;
                        }


                }
                if (same_place)
                {
                    filtr_conts.Push(contours[i]);
                }
            }
            return filtr_conts;
        }

        static public VectorOfVectorOfPoint illum_same_centres(VectorOfVectorOfPoint contours, double same_dist = 3)
        {
            if (contours == null) return contours;
            var filtr_conts = new VectorOfVectorOfPoint();
            for (int i = 0; i < contours.Size; i++)
            {

                bool same_place = false;
                for (int j = 0; j < contours.Size; j++)
                {
                    if (i != j)
                        if (distContours(contours[i], contours[j]) < same_dist && CvInvoke.ContourArea(contours[i]) > CvInvoke.ContourArea(contours[j]))
                        {

                            same_place = true;
                        }


                }
                if (!same_place)
                {
                    filtr_conts.Push(contours[i]);
                }
            }
            return filtr_conts;
        }
        static public VectorOfVectorOfPoint size_filter(VectorOfVectorOfPoint contours, double min_size = double.MinValue, double max_size = double.MaxValue)
        {
            var filtr_conts = new VectorOfVectorOfPoint();
            for (int i = 0; i < contours.Size; i++)
            {
                if (CvInvoke.ContourArea(contours[i]) > min_size && CvInvoke.ContourArea(contours[i]) < max_size)
                {
                    filtr_conts.Push(contours[i]);
                }
            }
            return filtr_conts;
        }

        static double dist(System.Drawing.PointF p1, System.Drawing.PointF p2)
        {
            return Math.Sqrt((p1.X - p2.X) * (p1.X - p2.X) + (p1.Y - p2.Y) * (p1.Y - p2.Y));
        }
        static double distContours(VectorOfPoint c1, VectorOfPoint c2)
        {
            return dist(findCentrCont(c1), findCentrCont(c2));
        }

        static public System.Drawing.PointF[] get_pc_conts(VectorOfVectorOfPoint contours)
        {
            if (contours == null) return null;
            var pcs = new System.Drawing.PointF[contours.Size];
            for (int i = 0; i < contours.Size; i++)
            {
                pcs[i] = findCentrCont(contours[i]);
            }
            return pcs;
        }
        static VectorOfVectorOfPoint sameContours_cv(VectorOfVectorOfPoint contours)
        {
            var conts_fil = new VectorOfVectorOfPoint();
            var conts_cv = ContourCV.contourCVs(contours);
            Console.WriteLine(contours.Size);
            int mult = 4;
            var im = new Image<Gray, byte>(mult * contours.Size, mult * contours.Size);
            for (int i = 0; i < contours.Size; i++)
            {
                bool add = false;
                for (int j = 0; j < contours.Size; j++)
                {
                    if (i != j)
                    {

                        double match = CvInvoke.MatchShapes(conts_cv[i].cont_orig, conts_cv[j].cont_orig, ContoursMatchType.I1);
                        //Console.WriteLine(i + " " + j + " " + match);
                        match *= 100;
                        if (match < 5 && match != 0)
                        {
                            add = true;

                        }
                        if (match > 255)
                        {
                            match = 255;
                        }
                        for (int k1 = 0; k1 < mult; k1++)
                        {
                            for (int k2 = 0; k2 < mult; k2++)
                            {
                                im.Data[mult * j + k1, mult * i + k2, 0] = (byte)(255 - match);
                            }
                        }


                    }

                }
                if (add)
                {
                    conts_fil.Push(contours[i]);
                }
            }

            CvInvoke.Imshow("match", im);
            return conts_fil;
        }
        static public double sumHuMom(VectorOfPoint cont)
        {
            var M = CvInvoke.Moments(cont);
            var ms = CvInvoke.HuMoments(M);

            var mass_2 = 0d;
            for (int j = 0; j < ms.Length; j++)
            {
                mass_2 += ms[j];
            }
            return mass_2;
        }
        public static VectorOfVectorOfPoint sameContours(VectorOfVectorOfPoint contours, double err_form = 0.115, double err_area = 0.85)
        {
            var clasters = new List<VectorOfVectorOfPoint>();
            // Console.WriteLine("------------------------");
            for (int i = 0; i < contours.Size; i++)
            {

                if (i == 0)
                {
                    clasters.Add(new VectorOfVectorOfPoint(new VectorOfPoint[] { contours[i] }));
                }
                else
                {
                    bool added = false;
                    for (int j = 0; j < clasters.Count; j++)
                    {
                        var area_cur = CvInvoke.ContourArea(contours[i]);

                        var area_clast = areaAver(clasters[j]);

                        //Console.WriteLine(" i: " + i + " j: " + j + " area_clast: " + area_clast + " perim_clast: " + perim_clast + " area_cur: " + area_cur + " perim_cur: " + perim_cur);
                        if (Math.Abs(sumHuMom(contours[i]) - HuMomAver(clasters[j])) < HuMomAver(clasters[j]) * err_form &&
                            Math.Abs(area_cur - area_clast) < area_clast * err_area)
                        {
                            clasters[j].Push(contours[i]);
                            added = true;
                            break;
                        }
                    }
                    if (!added)
                    {
                        clasters.Add(new VectorOfVectorOfPoint(new VectorOfPoint[] { contours[i] }));
                    }
                }
            }

            int max = int.MinValue;
            int i_max = 0;
            for (int i = 0; i < clasters.Count; i++)
            {
                if (clasters[i].Size > max)
                {
                    i_max = i;
                    max = clasters[i].Size;
                }
                // Console.WriteLine("clasters[i].Size: "+ clasters[i].Size);
            }
            if (clasters.Count == 0)
            {
                return null;
            }
            return clasters[i_max];
        }




        static List<ContourCV> filterContours(VectorOfVectorOfPoint contours)
        {
            var clasters = new List<List<ContourCV>>();
            var err = 0.65;
            Console.WriteLine("------------------------");
            var histogr_cont = new int[30];
            var histogr_cont_per = new int[30];
            var histogr_cont_area = new int[30];

            for (int i = 0; i < contours.Size; i++)
            {
                var cont = new ContourCV(contours[i]);
                if (i == 0)
                {
                    clasters.Add(new List<ContourCV>(new ContourCV[] { cont }));
                }
                else
                {
                    bool added = false;
                    for (int j = 0; j < clasters.Count; j++)
                    {
                        /*var area_clast = areaAver(clasters[j]);
                        var perim_clast = perimAver(clasters[j]);
                        var fig_clast = area_clast / perim_clast;*/
                        //Console.WriteLine(" i: " + i + " j: " + j + " area_clast: " + area_clast + " perim_clast: " + perim_clast + " area_cur: " + area_cur + " perim_cur: " + perim_cur);

                        if (true)
                        {
                            clasters[j].Add(cont);
                            added = true;
                            break;
                        }
                    }
                    if (!added)
                    {
                        clasters.Add(new List<ContourCV>(new ContourCV[] { cont }));
                    }
                }
            }

            for (int i = 0; i < histogr_cont.Length; i++)
            {
                // Console.WriteLine(i + " " + histogr_cont[i]);
            }
            int max = int.MinValue;
            int i_max = 0;
            //Console.WriteLine("clasters[i].Size______________");
            for (int i = 0; i < clasters.Count; i++)
            {
                /*if(clasters[i].Size>max)
                {
                    max = clasters[i].Size;
                    i_max = i;
                }*/
                if (clasters[i].Count == 84)
                {
                    i_max = i;

                }
                //Console.WriteLine(clasters[i].Size);
            }
            // Console.WriteLine("clasters[i].Size");
            if (clasters.Count == 0)
            {
                return null;
            }
            return clasters[i_max];
        }
        public static System.Drawing.PointF findCentrCont(VectorOfPoint contour)
        {

            var M = CvInvoke.Moments(contour);
            var cX = M.M10 / M.M00;
            var cY = M.M01 / M.M00;
            var p = new System.Drawing.PointF((float)cX, (float)cY);
            return p;
        }
        public static System.Drawing.PointF[] findCentres(VectorOfVectorOfPoint contours)
        {
            if (contours == null)
            {
                return null;
            }
            var ps = new System.Drawing.PointF[contours.Size];
            for (int i = 0; i < contours.Size; i++)
            {
                ps[i] = findCentrCont(contours[i]);
            }
            return ps;
        }
        static double areaAver(VectorOfVectorOfPoint contours)
        {
            double area_sum = 0;
            for (int i = 0; i < contours.Size; i++)
            {
                area_sum += CvInvoke.ContourArea(contours[i]);
            }
            return area_sum / contours.Size;
        }
        static double perimAver(VectorOfVectorOfPoint contours)
        {
            double perim_sum = 0;
            for (int i = 0; i < contours.Size; i++)
            {
                perim_sum += CvInvoke.ArcLength(contours[i], true);
            }
            return perim_sum / contours.Size;
        }
        static double figAver(VectorOfVectorOfPoint contours)
        {
            var areaAv = areaAver(contours);
            var perimAv = perimAver(contours);
            return areaAv / perimAv;
        }
        static double HuMomAver(VectorOfVectorOfPoint contours)
        {
            double humom = 0;
            for (int i = 0; i < contours.Size; i++)
            {
                humom += sumHuMom(contours[i]);
            }
            return humom / contours.Size;
        }
        static Size calcSize(Size size)
        {
            var w = 600;
            var k1 = (double)size.Width / (double)w;
            var w_1 = (int)((double)size.Width / (double)k1);
            var h_1 = (int)((double)size.Height / (double)k1);
            return new Size(w_1, h_1);
        }
        static public Image<Gray, byte> sobel(Image<Gray, byte> im)
        {
            var size_1 = calcSize(im.Size);
            var im_sob = new Image<Gray, byte>(im.Size);
            im.CopyTo(im_sob);
            //CvInvoke.Resize(im, im_sob, size_1);
            var gray_x = im_sob.Sobel(1, 0, 3);
            var gray_y = im_sob.Sobel(0, 1, 3);


            for (int x = 0; x < im_sob.Width; x++)
            {
                for (int y = 0; y < im_sob.Height; y++)
                {
                    var sob = (int)(Math.Abs(gray_x.Data[y, x, 0]) + Math.Abs(gray_y.Data[y, x, 0]));
                    if (sob > 255)
                    {
                        im_sob.Data[y, x, 0] = 255;
                    }
                    else
                    {
                        im_sob.Data[y, x, 0] = (byte)sob;
                    }

                }
            }
            gray_x = null;
            gray_y = null;
            GC.Collect();
            return im_sob;
        }

        static System.Drawing.PointF[] orderPoints(System.Drawing.PointF[] ps, Size size_patt)
        {

            var mainDiag = findMainDiag(ps);
            var step = mainDiag[2];
            var angle = calcAngleX(ps[mainDiag[0]], ps[mainDiag[1]]);//!!!add if dx small rot Y
            var additDiag = findAdditDiag(ps, angle);
            var starts = findStarts(ps, mainDiag, additDiag);
            //Console.WriteLine("mainDiag[0,1] " + " " + mainDiag[0] + " " + mainDiag[1] + " addDiag[0,1] " + " " + additDiag[0] + " " + additDiag[1]);

            var inds_ord = findAllLines(ps, starts, step);

            var ind_size = ordBySize(inds_ord, size_patt);
            if (!checkTransp(ind_size))
            {
                Console.WriteLine("ind_size not_regular");
                return null;
            }
            if (ind_size == null)
            {
                Console.WriteLine("ind_size NULL");
                return null;
            }
            var arr_def = arrFromP_2(ps, ind_size, size_patt);

            if (arr_def == null) { Console.WriteLine("arr_def1 NULL"); }
            arr_def = arr_zero_to_up(arr_def);
            if (arr_def == null) { Console.WriteLine("arr_def2 NULL"); return null; }
            return unif_points(arr_def);
        }
        static System.Drawing.PointF[,] orderPoints_assym(System.Drawing.PointF[] ps, Size size_patt)
        {

            var mainDiag = findMainDiag(ps);
            var step = mainDiag[2];
            var angle = calcAngleX(ps[mainDiag[0]], ps[mainDiag[1]]);
            var additDiag = findAdditDiag(ps, angle);
            additDiag[2] = mainDiag[2];
            var inds_ps = new int[size_patt.Width * size_patt.Height][];
            for (int i = 0; i < inds_ps.Length; i++)
            {
                inds_ps[i] = new int[] { -1, -1 };
            }

            var starts1 = findStarts_asym(ps, mainDiag, additDiag);
            var inds_ord1 = findAllLines(ps, starts1, step);
            var ind_size1 = ordBySize(inds_ord1, size_patt);
            inds_ps = set_inds_from_lines(inds_ps, inds_ord1, 0);
            if (ind_size1 == null)
            {
                //Console.WriteLine("ind_size NULL");
                return null;
            }
            mainDiag = new int[] { mainDiag[1], mainDiag[0], mainDiag[2] };
            //additDiag = new int[] { additDiag[1], additDiag[0], mainDiag[2] };
            var starts2 = findStarts_asym(ps, additDiag, mainDiag);
            var inds_ord2 = findAllLines(ps, starts2, step);
            var ind_size2 = ordBySize(inds_ord2, size_patt);
            inds_ps = set_inds_from_lines(inds_ps, inds_ord2, 1);
            if (ind_size2 == null)
            {
                //Console.WriteLine("ind_size NULL");
                return null;
            }

            return arrFromP_2d(ps, inds_ps, new Size(inds_ord1.Length, inds_ord2.Length));
        }

        static int[][] set_inds_from_lines(int[][] inds_patt, int[][] inds_lines, int coord)
        {
            for (int i = 0; i < inds_lines.Length; i++)
            {
                for (int j = 0; j < inds_lines[i].Length; j++)
                {
                    var ind_p = inds_lines[i][j];
                    inds_patt[ind_p][coord] = i;
                }
            }

            return inds_patt;
        }

        static public System.Drawing.PointF[] findGab(System.Drawing.PointF[] ps)
        {
            var mainDiag = findMainDiag(ps);
            var step = mainDiag[2];
            var angle = calcAngleX(ps[mainDiag[0]], ps[mainDiag[1]]);//!!!add if dx small rot Y
            var additDiag = findAdditDiag(ps, angle);

            return new System.Drawing.PointF[]
            {
                ps[mainDiag[0]], ps[additDiag[0]],ps[mainDiag[1]], ps[additDiag[1]]
            };
        }
        static int[][] ordBySize(int[][] inds, Size size)
        {
            if (inds == null)
            {
                Console.WriteLine("ordBySize inds NULL");
                return null;
            }
            if (inds.Length != size.Height)
            {
                return transpose(inds);
            }
            else
            {
                return inds;
            }
        }

        static int[][] transpose(int[][] inds)
        {
            if (!checkTransp(inds))
            {
                Console.WriteLine("TRANSP FALSE");
                return inds;
            }
            var inds_tr = new int[inds[0].Length][];
            for (int i = 0; i < inds_tr.Length; i++)
            {
                inds_tr[i] = new int[inds.Length];
            }
            for (int i = 0; i < inds.Length; i++)
            {
                for (int j = 0; j < inds[i].Length; j++)
                {
                    inds_tr[j][i] = inds[i][j];
                }
            }
            return inds_tr;
        }
        static bool checkTransp(int[][] matr)
        {
            if (matr == null)
            {
                return false;
            }
            if (matr.Length == 0)
            {
                return false;
            }
            if (matr[0] == null)
            {
                return false;
            }

            var len1 = matr[0].Length;
            if (len1 == 0)
            {
                return false;
            }
            for (int i = 0; i < matr.Length; i++)
            {
                if (matr[i] == null)
                {
                    return false;
                }
                if (matr[i].Length != len1)
                {
                    return false;
                }
            }
            return true;
        }
        static int[] findMainDiag(System.Drawing.PointF[] ps)
        {
            // Console.WriteLine("P_LEN : " + ps.Length);
            var max = float.MinValue;
            var min = float.MaxValue;
            int ind1 = 0;
            int ind2 = 0;
            for (int i = 0; i < ps.Length; i++)
            {
                for (int j = i + 1; j < ps.Length; j++)
                {
                    var dist = distSq(ps[i], ps[j]);
                    if (dist > max)
                    {
                        max = dist;
                        ind1 = i;
                        ind2 = j;
                    }
                    if (dist < min)
                    {
                        min = dist;
                        //Console.WriteLine("min: "+min);
                    }
                }
            }
            return new int[] { ind1, ind2, (int)Math.Sqrt(min) };
        }

        static int[] findAdditDiag(System.Drawing.PointF[] ps, double angle)
        {
            var matAffMatr = new Matrix<double>(2, 3);
            CvInvoke.GetRotationMatrix2D(new System.Drawing.PointF(0, 0), angle, 1, matAffMatr);
            var ps_rot = UtilOpenCV.transfAffine(ps, matAffMatr);
            return findAdditFromRot(ps_rot);
        }

        static int[] findLinePoints(System.Drawing.PointF[] ps, int p1, int p2, float min)
        {
            var angle = calcAngleX(ps[p1], ps[p2]);
            var matAffMatr = new Matrix<double>(2, 3);
            CvInvoke.GetRotationMatrix2D(new System.Drawing.PointF(0, 0), angle, 1, matAffMatr);
            var ps_rot = UtilOpenCV.transfAffine(ps, matAffMatr);
            //Console.WriteLine("y1: " + ps_rot[p1].Y+ " y2: " + ps_rot[p2].Y);
            return findLineFromRot(ps_rot, ps_rot[p1].Y, min);
        }

        static int[][] findStarts(System.Drawing.PointF[] ps, int[] main, int[] addit)
        {
            int st_line1 = main[0];
            int st_line2 = addit[1];
            if (ps[main[0]].Y < ps[main[1]].Y)
            {
                st_line1 = main[0];
                st_line2 = addit[1];
            }
            else
            {
                st_line1 = addit[0];
                st_line2 = main[1];
            }
            var line1 = findLinePoints(ps, main[0], addit[0], main[2]);
            var line1_sort = sortLine(ps, line1, st_line1);

            var line2 = findLinePoints(ps, main[1], addit[1], main[2]);
            var line2_sort = sortLine(ps, line2, st_line2);


            return new int[][] { line1_sort, line2_sort };
        }
        static int[][] findStarts_asym(System.Drawing.PointF[] ps, int[] main, int[] addit)
        {
            int st_line1 = main[0];
            int st_line2 = addit[1];


            var line1 = findLinePoints(ps, main[0], addit[0], main[2]);
            var line1_sort = sortLine(ps, line1, st_line1);

            var line2 = findLinePoints(ps, main[1], addit[1], main[2]);
            var line2_sort = sortLine(ps, line2, st_line2);


            return new int[][] { line1_sort, line2_sort };
        }
        static int[][] findAllLines(System.Drawing.PointF[] ps, int[][] starts, float min)
        {
            if (starts == null)
            {
                //Console.WriteLine("starts NULL");
                return null;
            }
            if (starts[0] == null || starts[1] == null)
            {
                //Console.WriteLine("starts[0] == null || starts[1] == null");
                return null;
            }
            if (starts[0].Length != starts[1].Length)
            {
                //Console.WriteLine("starts[0].Length!=starts[1].Length");
                //Console.WriteLine(starts[0].Length+" "+starts[1].Length);
                return null;
            }
            var inds_sort = new List<int[]>();
            var side1 = 0;
            var side2 = 0;
            if (ps[starts[0][0]].X < ps[starts[1][0]].X)
            {
                side1 = 0;
                side2 = 1;
            }
            else
            {
                side1 = 1;
                side2 = 0;
            }
            for (int i = 0; i < starts[0].Length; i++)
            {
                var line = findLinePoints(ps, starts[side1][i], starts[side2][i], min);
                var line_sort = sortLine(ps, line, starts[side1][i]);
                inds_sort.Add(line_sort);
            }
            return inds_sort.ToArray();
        }
        static float distSq(System.Drawing.PointF p1, System.Drawing.PointF p2)
        {
            return (p1.X - p2.X) * (p1.X - p2.X) + (p1.Y - p2.Y) * (p1.Y - p2.Y);
        }
        static double calcAngleX_o(System.Drawing.PointF p1, System.Drawing.PointF p2)
        {
            if (Math.Abs(p1.X - p2.X) <= 0.001)
            {
                return toDegree(Math.PI / 2);
            }
            return toDegree(Math.Atan((p1.Y - p2.Y) / (p1.X - p2.X)));
        }
        static double calcAngleX(System.Drawing.PointF p1, System.Drawing.PointF p2)
        {
            var v1 = new Point3d_GL(p1.X - p2.X, p1.Y - p2.Y);
            var v2 = new Point3d_GL(1);
            var angle = Math.Sign(p1.Y - p2.Y) * Math.Acos(v1 ^ v2);
            return toDegree(angle);
        }
        static double toDegree(double rad)
        {
            return 180 * rad / 3.1415926535;
        }
        static int[] findAdditFromRot(System.Drawing.PointF[] ps)
        {
            var maxY = float.MinValue;
            var minY = float.MaxValue;
            int i_min = 0;
            int i_max = 0;
            for (int i = 0; i < ps.Length; i++)
            {
                var y = ps[i].Y;
                if (y > maxY)
                {
                    maxY = y;
                    i_max = i;
                }
                if (y < minY)
                {
                    minY = y;
                    i_min = i;
                }
            }
            return new int[] { i_min, i_max, 0 };
        }
        static int[] findLineFromRot(System.Drawing.PointF[] ps, float offset, float _min)
        {
            var min = (float)Math.Sqrt(_min);
            var inds = new List<int>();
            float wind = 0.5f;
            for (int i = 0; i < ps.Length; i++)
            {
                var y = ps[i].Y - offset;
                //Console.WriteLine("y: " + y);
                if (y < wind * min && y > -wind * min)
                {
                    inds.Add(i);
                }
            }
            //  Console.WriteLine("len: " + inds.Count + " min "+min);
            return inds.ToArray();
        }

        static int[] sortLine(System.Drawing.PointF[] ps, int[] _inds, int start_ind)
        {
            var inds_sort = new List<int>();
            var inds = new int[_inds.Length];
            _inds.CopyTo(inds, 0);
            var ind_st = getInd(inds, start_ind);
            if (ind_st < 0)
            {
                return null;
            }
            var st = _inds[ind_st];
            inds_sort.Add(st);
            inds = removeInd(inds, st);
            for (int i = 0; i < _inds.Length - 1; i++)
            {

                var next = findNext(ps, inds, st);
                st = next;
                inds_sort.Add(st);
                inds = removeInd(inds, st);
            }
            return inds_sort.ToArray();
        }
        static int findNext(System.Drawing.PointF[] ps, int[] inds, int ind)
        {
            if (inds.Length == 1)
            {
                return inds[0];
            }
            var min = float.MaxValue;
            int ind_min = 0;

            for (int i = 0; i < inds.Length; i++)
            {

                var dist = distSq(ps[ind], ps[inds[i]]);

                if (dist < min)
                {
                    min = dist;
                    ind_min = inds[i];
                    //Console.WriteLine("min: " + min+ " ind_min: " + ind_min);
                }

            }
            return ind_min;
        }

        static int getInd(int[] arr, int val)
        {
            for (int i = 0; i < arr.Length; i++)
            {
                if (arr[i] == val)
                {
                    return i;
                }
            }
            return int.MinValue;
        }

        static int[] removeInd(int[] arr, int val)//special
        {

            var inds = new List<int>();
            for (int i = 0; i < arr.Length; i++)
            {
                if (arr[i] != val)
                {
                    inds.Add(arr[i]);
                }
            }
            return inds.ToArray();
        }

        static System.Drawing.PointF[] arrFromP(System.Drawing.PointF[] ps, int[] ind)
        {
            var ps_arr = new List<System.Drawing.PointF>();
            for (int i = 0; i < ind.Length; i++)
            {
                ps_arr.Add(ps[ind[i]]);
            }
            return ps_arr.ToArray();
        }

        static System.Drawing.PointF[] arrFromP(System.Drawing.PointF[] ps, int[][] ind)
        {
            var ps_arr = new List<System.Drawing.PointF>();
            for (int i = 0; i < ind.Length; i++)
            {
                if (ind[i] != null)
                {
                    for (int j = 0; j < ind[i].Length; j++)
                    {

                        ps_arr.Add(ps[ind[i][j]]);
                    }
                }

            }


            return ps_arr.ToArray();
        }

        static System.Drawing.PointF[,] arrFromP_2(System.Drawing.PointF[] ps, int[][] ind, Size size)
        {
            if (ind == null) { Console.WriteLine("ind == null"); return null; }
            if (ind.Length == 0) { Console.WriteLine("ind.Length == 0"); return null; }
            if (ind[0] == null) { Console.WriteLine("ind[0] == null"); return null; }
            if (ind[0].Length == 0) { Console.WriteLine("ind[0].Length == 0"); return null; }
            if (ind.Length * ind[0].Length != size.Width * size.Height) { Console.WriteLine("ind.Length * ind[0].Length!=size.Width * size.Height " + ind.Length + " " + ind[0].Length + " " + size.Width + " " + size.Height); return null; }
            var ps_arr = new System.Drawing.PointF[ind.Length, ind[0].Length];

            for (int i = 0; i < ind.Length; i++)
            {
                if (ind[i] != null)
                {
                    for (int j = 0; j < ind[i].Length; j++)
                    {
                        ps_arr[i, j] = ps[ind[i][j]];
                    }
                }
            }
            return ps_arr;
        }

        static System.Drawing.PointF[,] arr_zero_to_up(System.Drawing.PointF[,] ps)
        {
            float k = 1f;
            if (ps == null) return null;
            var ps_zu = new System.Drawing.PointF[ps.GetLength(0), ps.GetLength(1)];
            var psc = new System.Drawing.PointF[] { ps[0, 0], ps[ps.GetLength(0) - 1, 0], ps[0, ps.GetLength(1) - 1], ps[ps.GetLength(0) - 1, ps.GetLength(1) - 1] };
            var y_min = float.PositiveInfinity;
            var i_min = 0;
            for (int i = 0; i < psc.Length; i++)
            {
                if (psc[i].Y + k * psc[i].X < y_min)
                {
                    y_min = psc[i].Y + k * psc[i].X;
                    i_min = i;
                }
            }
            if (i_min == 0)
            {
                for (int i = 0; i < ps_zu.GetLength(0); i++)
                {
                    for (int j = 0; j < ps_zu.GetLength(1); j++)
                    {
                        ps_zu[i, j] = ps[i, j];
                    }
                }
            }
            else if (i_min == 1)
            {
                for (int i = 0; i < ps_zu.GetLength(0); i++)
                {
                    for (int j = 0; j < ps_zu.GetLength(1); j++)
                    {
                        ps_zu[i, j] = ps[ps.GetLength(0) - 1 - i, j];
                    }
                }
            }
            else if (i_min == 2)
            {
                for (int i = 0; i < ps_zu.GetLength(0); i++)
                {
                    for (int j = 0; j < ps_zu.GetLength(1); j++)
                    {
                        ps_zu[i, j] = ps[i, ps.GetLength(1) - 1 - j];
                    }
                }
            }
            else if (i_min == 3)
            {
                for (int i = 0; i < ps_zu.GetLength(0); i++)
                {
                    for (int j = 0; j < ps_zu.GetLength(1); j++)
                    {
                        ps_zu[i, j] = ps[ps.GetLength(0) - 1 - i, ps.GetLength(1) - 1 - j];
                    }
                }
            }
            return ps_zu;
        }
        static System.Drawing.PointF[] unif_points(System.Drawing.PointF[,] ps)
        {
            var ps_un = new List<System.Drawing.PointF>();
            for (int i = 0; i < ps.GetLength(0); i++)
            {
                for (int j = 0; j < ps.GetLength(1); j++)
                {
                    ps_un.Add(ps[i, j]);
                }
            }
            return ps_un.ToArray();
        }

        static System.Drawing.PointF[,] arrFromP_2d(System.Drawing.PointF[] ps, int[][] ind, Size size)
        {
            var ps_arr = new System.Drawing.PointF[size.Width, size.Height];
            int k = 0;
            for (int i = 0; i < size.Width; i++)
            {
                for (int j = 0; j < size.Height; j++)
                {

                    if (k < ps.Length)
                    {
                        ps_arr[ind[k][0], ind[k][1]] = ps[k]; k++;
                    }

                }
            }
            return ps_arr;
        }
        static System.Drawing.PointF[,] arr2FromP(System.Drawing.PointF[] ps, int[][] ind)
        {
            var ps_arr2 = new System.Drawing.PointF[ind.Length, ind[0].Length];
            var ps_list = new List<System.Drawing.PointF>();
            var dist = 0d;
            for (int i = 0; i < ind.Length; i++)
            {
                for (int j = 0; j < ind[i].Length; j++)
                {

                    ps_list.Add(ps[ind[i][j]]);
                    //dist = distSq(ps_list[ps_list.Count - 1], ps_list[ps_list.Count - 2]);
                    ps_arr2[i, j] = ps[ind[i][j]];
                }
            }
            return ps_arr2;
        }
    }
}