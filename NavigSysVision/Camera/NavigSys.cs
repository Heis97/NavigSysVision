using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using Emgu.CV.CvEnum;
using Emgu.CV.Structure;
using Emgu.CV.Util;
using Emgu.CV;
using Emgu.CV.Aruco;
using System.Drawing;
using System.ComponentModel;
using System.Drawing.Design;

using System.Text.Json;


using Emgu.CV.Dnn;
using Accord.Math;
using System.Reflection;
using System.Text.Json;
using System.Text.Json.Serialization;
using Accord.Statistics;
using System.Text;

namespace opengl3
{



    public class ToolDef
    {
        [JsonPropertyName("ind")] public int Ind { get; set; }
        [JsonPropertyName("err")] public double Err { get; set; }
        [JsonPropertyName("points")] public double[][] Points { get; set; } = Array.Empty<double[]>();

        [JsonIgnore]
        public Point3d_GL[] Local =>
            Points.Select(p => new Point3d_GL(p[0], p[1], p[2])).ToArray();


        double[] dists = new double[1];


        Matrix<double> matrix_frame = null;

        public Matrix<double> FitPose(Point3d_GL[] measured, out double rms) => FitPoints(Local, measured, out rms);

        /// <summary>поза по найденным точкам: measured в порядке Local, exist = false - маркер не найден (нужно не меньше 3 точек)</summary>
        public Matrix<double>? FitPoseSubset(Point3d_GL[] measured, out double rms)
        {
            rms = -1;
            var loc = Local;
            var l = new List<Point3d_GL>();
            var m = new List<Point3d_GL>();
            for (int k = 0; k < loc.Length && k < measured.Length; k++)
            {
                if (!measured[k].exist) continue;
                l.Add(loc[k]);
                m.Add(measured[k]);
            }
            if (l.Count < 3) return null;
            return FitPoints(l.ToArray(), m.ToArray(), out rms);
        }

        static Matrix<double> FitPoints(Point3d_GL[] l, Point3d_GL[] measured, out double rms)
        {
            int n = l.Length;
            var cl = new Point3d_GL(); var cw = new Point3d_GL();
            for (int k = 0; k < n; k++) { cl = cl + l[k]; cw = cw + measured[k]; }
            cl = cl / n; cw = cw / n;

            var H = new Matrix<double>(3, 3);
            for (int k = 0; k < n; k++)
            {
                var a = l[k] - cl; var b = measured[k] - cw;
                double[] av = { a.x, a.y, a.z }, bv = { b.x, b.y, b.z };
                for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) H[r, c] += av[r] * bv[c];
            }

            var S = new Matrix<double>(3, 1); var U = new Matrix<double>(3, 3); var Vt = new Matrix<double>(3, 3);
            CvInvoke.SVDecomp(H, S, U, Vt, SvdFlag.Default);
            var R = Vt.Transpose() * U.Transpose();
            if (CvInvoke.Determinant(R) < 0)                 // защита от зеркального решения
            {
                for (int c = 0; c < 3; c++) Vt[2, c] *= -1;
                R = Vt.Transpose() * U.Transpose();
            }

            var M = UtilMatr.eye_matr(4);
            for (int r = 0; r < 3; r++)
            {
                for (int c = 0; c < 3; c++) M[r, c] = R[r, c];
                M[r, 3] = (r == 0 ? cw.x : r == 1 ? cw.y : cw.z)
                        - (R[r, 0] * cl.x + R[r, 1] * cl.y + R[r, 2] * cl.z);
            }

            double s = 0;
            for (int k = 0; k < n; k++) s += Math.Pow((Transform(M, l[k]) - measured[k]).magnitude(), 2);
            rms = Math.Sqrt(s / n);
            return M;
        }
        public static Point3d_GL Transform(Matrix<double> M, Point3d_GL p) => new Point3d_GL(
            M[0, 0] * p.x + M[0, 1] * p.y + M[0, 2] * p.z + M[0, 3],
            M[1, 0] * p.x + M[1, 1] * p.y + M[1, 2] * p.z + M[1, 3],
            M[2, 0] * p.x + M[2, 1] * p.y + M[2, 2] * p.z + M[2, 3]);
        /// <summary>предел числа просмотренных вариантов в find_tool_search (защита от зависания при очень большом числе точек)</summary>
        public static int search_max_nodes = 200000;

        /// <summary>
        /// Поиск инструмента перебором: каждому маркеру модели сопоставляется кандидат (пара точек cam1-cam2) или "не виден".
        /// Точка каждой камеры используется не больше одного раза (used1/used2 - уже занятые другими инструментами),
        /// расстояния между выбранными кандидатами должны совпадать с расстояниями модели в пределах Err.
        /// Из допустимых вариантов берётся тот, где видно больше маркеров, при равенстве - с меньшей ошибкой подгонки позы.
        /// Ложные пары (маркеры на одной эпиполярной линии) не проходят по расстояниям, поэтому выбор однозначный,
        /// если в модели нет двух одинаковых наборов расстояний.
        /// </summary>
        /// <param name="cand_inds">индекс кандидата для каждого маркера модели, -1 - не найден</param>
        /// <returns>точки в порядке Local (exist = false - маркер не найден) или null, если найдено меньше min_pts</returns>
        public Point3d_GL[]? find_tool_search(List<StereoCamera.StereoCand> cands, HashSet<int> used1, HashSet<int> used2, int min_pts, out int[] cand_inds)
        {
            var loc = Local;
            int N = loc.Length;
            cand_inds = new int[N];
            for (int k = 0; k < N; k++) cand_inds[k] = -1;
            if (cands == null || cands.Count < min_pts || N < min_pts) return null;

            var DL = new double[N, N];
            for (int a = 0; a < N; a++) for (int b = 0; b < N; b++) DL[a, b] = (loc[a] - loc[b]).magnitude();
            int C = cands.Count;
            var DC = new double[C, C];
            for (int a = 0; a < C; a++) for (int b = a + 1; b < C; b++) DC[a, b] = DC[b, a] = (cands[a].p - cands[b].p).magnitude();

            var cur = new int[N];
            var best = new int[N];
            int best_n = 0;
            double best_rms = double.MaxValue;
            int nodes = 0;
            var u1 = new HashSet<int>(used1);
            var u2 = new HashSet<int>(used2);

            void rec(int k, int n_set)
            {
                if (++nodes > search_max_nodes) return;
                if (n_set + (N - k) < Math.Max(min_pts, best_n)) return;   // уже не догнать лучший вариант
                if (k == N)
                {
                    var mloc = new List<Point3d_GL>();
                    var mmeas = new List<Point3d_GL>();
                    for (int q = 0; q < N; q++) if (cur[q] >= 0) { mloc.Add(loc[q]); mmeas.Add(cands[cur[q]].p); }
                    double rms;
                    FitPoints(mloc.ToArray(), mmeas.ToArray(), out rms);
                    if (n_set > best_n || (n_set == best_n && rms < best_rms))
                    {
                        best_n = n_set; best_rms = rms;
                        Array.Copy(cur, best, N);
                    }
                    return;
                }
                for (int c = 0; c < C; c++)
                {
                    var cd = cands[c];
                    if (u1.Contains(cd.i) || u2.Contains(cd.j)) continue;
                    bool ok = true;
                    for (int q = 0; q < k && ok; q++)
                        if (cur[q] >= 0 && Math.Abs(DC[c, cur[q]] - DL[k, q]) > Err) ok = false;
                    if (!ok) continue;
                    cur[k] = c; u1.Add(cd.i); u2.Add(cd.j);
                    rec(k + 1, n_set + 1);
                    u1.Remove(cd.i); u2.Remove(cd.j); cur[k] = -1;
                }
                cur[k] = -1;
                rec(k + 1, n_set);   // маркер k не виден
            }
            for (int k = 0; k < N; k++) cur[k] = -1;
            rec(0, 0);

            if (best_n < min_pts) return null;
            var res = new Point3d_GL[N];
            for (int k = 0; k < N; k++)
            {
                cand_inds[k] = best[k];
                res[k] = best[k] >= 0 ? cands[best[k]].p : Point3d_GL.notExistP();
            }
            return res;
        }

        public void comp_charachter_dists()
        {
            if (Local == null) return;
            if (Local.Length < 2) return;

            dists = new double[Local.Length - 1];
            for (int i = 0; i < dists.Length; i++)
            {
                dists[i] = (Local[i] - Local[Local.Length - 1]).magnitude();
            }
        }
        public Point3d_GL[] find_tool(Point3d_GL[] ps)
        {
            if (ps.Length < Local.Length) return null;
            var ps_out = new Point3d_GL[dists.Length + 1];
            int ind_main_p = -1;
            for (int i = 0; i < ps.Length; i++)
            {
                var cur_dists = new double[ps.Length];
                Array.Fill(cur_dists, -1);

                bool one_dist_have = false;
                for (int j = 0; j < ps.Length; j++)
                {
                    if (i != j)
                    {
                        cur_dists[j] = (ps[j] - ps[i]).magnitude();

                        if (Math.Abs(cur_dists[j] - dists[0]) < Err)
                        {
                            one_dist_have = true;
                        }
                    }
                }

                if (one_dist_have)
                {
                    ind_main_p = i;
                    var dist_have = new int[dists.Length];
                    var dists_real = new double[dists.Length];
                    Array.Fill(dist_have, -1);

                    for (int j = 0; j < cur_dists.Length; j++)
                    {
                        for (int k = 0; k < dists.Length; k++)
                        {
                            if (Math.Abs(cur_dists[j] - dists[k]) < Err && cur_dists[j] > 0)
                            {
                                dist_have[k] = j;
                                dists_real[k] = cur_dists[j];
                            }
                        }
                    }

                    var all_dist_have = true;
                    for (int k = 0; k < dists.Length; k++)
                    {

                        if (dist_have[k] >= 0)
                        {
                            ps_out[k] = ps[dist_have[k]];
                            //Console.Write(Math.Round(dists[k], 2) + "=" + Math.Round(dists_real[k], 2)+";        ");
                        }
                        else
                        {
                            all_dist_have = false;
                        }
                    }
                    //Console.WriteLine();
                    if (all_dist_have)
                    {
                        ps_out[ps_out.Length - 1] = ps[ind_main_p];
                        return ps_out;
                    }
                }
            }

            return null;
        }
    }

    public class ToolLibrary
    {
        [JsonPropertyName("tools")] public List<ToolDef> Tools { get; set; } = new();

        static readonly JsonSerializerOptions opts = new() { WriteIndented = true };

        public static ToolLibrary Load(string path)
        {
            var lib = JsonSerializer.Deserialize<ToolLibrary>(File.ReadAllText(path), opts)!;
            foreach (var t in lib.Tools)
            {
                t.Points = ToArr(Point3d_GL.ToLocal(t.Local));
                t.comp_charachter_dists();
            }

            return lib;
        }

        public void Save(string path) => File.WriteAllText(path, JsonSerializer.Serialize(this, opts));

        public static double[][] ToArr(Point3d_GL[] ps) =>
            ps.Select(p => new[] { Math.Round(p.x, 3), Math.Round(p.y, 3), Math.Round(p.z, 3) }).ToArray();

        public Point3d_GL[][] tools_ps(Point3d_GL[] ps)
        {
            var tools_ps_arr = new Point3d_GL[Tools.Count][];
            for (int i = 0; i < Tools.Count; i++)
            {
                tools_ps_arr[i] = Tools[i].find_tool(ps);
            }
            return tools_ps_arr;
        }


    }





    public class NavigVision
    {
        VideoCapture[] videoCaptures = new VideoCapture[4];
        volatile IntPtr[] camera_ind_ptr = new IntPtr[] { (IntPtr)0, (IntPtr)0, (IntPtr)0, (IntPtr)0, (IntPtr)0, (IntPtr)0, (IntPtr)0 };
        //Size cameraSize = new Size(1280, 720);

        Size cameraSize = new Size(1920, 1080);
        volatile Mat[] mat_global = new Mat[6];
        int cam1_ind = 0;
        int cam2_ind = 1;
        int cams_num = 2;
        readonly object mat_lock = new object();
        TCPserver _TCPserver1;
        Thread server_thread1;
        StereoCamera stereo_cam;
        /// <summary>true - заново откалибровать стерео по кадрам и перезаписать файл stereo_*.txt</summary>
        bool recalibrate_stereo = false;

        ToolLibrary navig_tools;
        public NavigVision()
        {
            navig_tools = new ToolLibrary();
            /*var tool1 = new ToolDef();
            tool1.Ind = 1;
            tool1.Points = new double[][] { new double[] { 0, 0, 0 }, new double[] { 0, 10, 0 }, new double[] { 10, 0, 0 } };
            tools.Tools.Add(tool1);
            tools.Save("tools_navig.json");*/

            navig_tools = ToolLibrary.Load("tools_navig.json");
            navig_tools.Save("tools_navig.json");
            for (int i = 0; i < mat_global.Length; i++) mat_global[i] = new Mat();
            init_ring();
            var conf1 = "cam1_cal141226_2a.txt";
            var conf2 = "cam2_cal141226_2a.txt";
            var stereo_cal_1 = "cal141226_2";
            // готовый результат стереокалибровки: если файл есть, калибровка при запуске не выполняется
            var stereo_file = "stereo_" + stereo_cal_1 + ".txt";

            if (!recalibrate_stereo) stereo_cam = StereoCamera.load_stereo(stereo_file);

            if (stereo_cam == null)
            {
                Console.WriteLine("loadScanner");
                var cam1 = CameraCV.load_camera(conf1);
                var cam2 = CameraCV.load_camera(conf2);
                Console.WriteLine("load_camera");

                stereo_cam = new StereoCamera(new CameraCV[] { cam1, cam2 });

                var frms_stereo = FrameLoader.loadImages_stereoCV(@"cam1\" + stereo_cal_1, @"cam2\" + stereo_cal_1, FrameType.Pattern, false);
                stereo_cam.calibrate_stereo(frms_stereo, PatternType.Mesh, chess_size, markSize);
                // сохраняем только результат совместной калибровки по всем кадрам
                if (stereo_cam.stereo_rms >= 0) stereo_cam.save_stereo(stereo_file);
            }

            //cs0_inv = new Matrix<double>(4, 4);
            //CvInvoke.Invert(stereo_cam.cameraCVs[0].matrixCS, cs0_inv, DecompMethod.LU);
        }
        private void videoStart(int number, int num_imb = -1)
        {
            var capture = new VideoCapture(number, VideoCapture.API.DShow);

            var num_vid = num_imb;
            if (num_vid < 0) num_vid = number;
            videoCaptures[num_vid] = capture;
            /*capture.Set(CapProp.FrameWidth, cameraSize.Width);
            capture.Set(CapProp.FrameHeight, cameraSize.Height);d
            capture.Set(CapProp.Exposure, -11);
            capture.Set(CapProp.FourCC, VideoWriter.Fourcc('M', 'J', 'P', 'G'));*/

            capture.Set(CapProp.FrameWidth, cameraSize.Width);
            capture.Set(CapProp.FrameHeight, cameraSize.Height);
            capture.Set(CapProp.Backlight, 2);
            capture.Set(CapProp.Exposure, -5);

            // capture.Set(CapProp.AutoExposure, 0);
            // capture.Set(CapProp.Sharpness, 1000);   // экспозиция 1000 мкс
            capture.Set(CapProp.Gain, 0);
            capture.Set(CapProp.FourCC, VideoWriter.Fourcc('M', 'J', 'P', 'G'));
            //capture.Set(CapProp.Fps, 30);
            cameraSize.Width = (int)capture.Get(CapProp.FrameWidth);
            cameraSize.Height = (int)capture.Get(CapProp.FrameHeight);
            //videoCaptures[scanner_config.Cam1_ind]?.Set(CapProp.AutoExposure, 1);
            var fps = capture.Get(CapProp.Fps);
            Console.WriteLine("number: " + number + "; num_vid: " + num_vid + "; " + cameraSize.Width.ToString() + " " + cameraSize.Height.ToString() + " " + fps);
            //capture.SetCaptureProperty(CapProp.Contrast, 30);
            camera_ind_ptr[num_vid] = capture.Ptr;

            capture.ImageGrabbed += capturingVideo;
            capture.Start();
        }

        void drawCameras(VideoCapture cap)
        {
            // время прихода кадра - до декодирования, чтобы время Retrieve (MJPG) не добавляло разброс
            long t_arrive = System.Diagnostics.Stopwatch.GetTimestamp();
            int ind_cam = Array.IndexOf(camera_ind_ptr, cap.Ptr);
            if (ind_cam < 0 || ind_cam >= cams_num) return;

            var frame = new Mat();
            if (!cap.Retrieve(frame) || frame.IsEmpty) { frame.Dispose(); return; }

            Mat old;
            lock (mat_lock)
            {
                int pos = ring_pos[ind_cam];
                old = ring_mats[ind_cam][pos];
                ring_mats[ind_cam][pos] = frame;
                ring_t[ind_cam][pos] = t_arrive;
                frame_counter[ind_cam]++;
                ring_cnt[ind_cam][pos] = frame_counter[ind_cam];
                ring_pos[ind_cam] = (pos + 1) % RING;
                int hp = hist_pos[ind_cam];
                hist_cnt[ind_cam][hp] = frame_counter[ind_cam];
                hist_t[ind_cam][hp] = t_arrive;
                hist_pos[ind_cam] = (hp + 1) % HIST;
                mat_global[ind_cam] = frame;   // последний кадр камеры (освобождается через кольцевой буфер)
            }
            old?.Dispose();
        }

        // ---------- синхронизация кадров двух камер ----------
        // Камеры запускаются одним аппаратным триггером: на каждый импульс каждая камера отдаёт ровно один кадр.
        // Поэтому пара - это кадры с номерами N (камера 1) и N + cnt_offset (камера 2).
        // Время прихода кадра гуляет на несколько мс (декодирование MJPEG в потоке камеры), поэтому по нему
        // оценивается только сдвиг номеров - медианой по нескольким последним кадрам, а не каждая пара отдельно.

        /// <summary>сколько последних кадров каждой камеры хранится для подбора пары (6 кадров = 100 мс при 60 fps)</summary>
        const int RING = 6;
        Mat[][] ring_mats;
        long[][] ring_t;     // время прихода кадра, тики Stopwatch
        long[][] ring_cnt;   // номер кадра (с 1)
        int[] ring_pos = new int[6];
        /// <summary>история номеров и времени прихода кадров для оценки сдвига номеров</summary>
        const int HIST = 32;
        long[][] hist_cnt;
        long[][] hist_t;
        int[] hist_pos = new int[6];
        /// <summary>по скольким последним кадрам оценивается сдвиг номеров (медиана); меньше - быстрее реакция на потерю кадра</summary>
        int offset_window = 9;
        /// <summary>пара не используется для триангуляции, если время прихода её кадров различается больше чем на эту долю периода кадра</summary>
        double max_sync_period_frac = 0.7;
        /// <summary>постоянная задержка доставки кадров каждой камеры, мс (вычитается из времени прихода); при подборе по номеру обычно не нужна</summary>
        double[] cam_latency_ms = new double[6];
        long cnt_offset = 0;          // номер кадра камеры 2 минус номер кадра камеры 1 для одного импульса
        long cnt_offset_prev = long.MinValue;
        int cnt_offset_changes = 0;
        double period_ms_est = 0;     // период кадра, оценка по времени прихода
        // статистика для вывода в консоль
        int sync_n = 0, sync_bad = 0, sync_no_offset = 0;
        double sync_sum_ms = 0, sync_max_ms = 0;
        double sync_signed_sum_ms = 0;
        // время одного прохода основного цикла
        double loop_sum_ms = 0;
        int loop_n = 0;
        /// <summary>масштаб окон cam0/cam1 (1 - полный размер); на обработку не влияет</summary>
        double display_scale = 0.5;
        /// <summary>как часто печатать статистику синхронизации (число пар; 0 - не печатать)</summary>
        int sync_print_every = 300;

        void init_ring()
        {
            ring_mats = new Mat[cams_num][];
            ring_t = new long[cams_num][];
            ring_cnt = new long[cams_num][];
            hist_cnt = new long[cams_num][];
            hist_t = new long[cams_num][];
            for (int i = 0; i < cams_num; i++)
            {
                ring_mats[i] = new Mat[RING];
                ring_t[i] = new long[RING];
                ring_cnt[i] = new long[RING];
                hist_cnt[i] = new long[HIST];
                hist_t[i] = new long[HIST];
            }
        }

        bool find_hist_t(int cam, long cnt, out long t)
        {
            for (int k = 0; k < HIST; k++)
            {
                if (hist_cnt[cam][k] == cnt) { t = hist_t[cam][k]; return true; }
            }
            t = 0;
            return false;
        }

        /// <summary>
        /// Оценка периода кадра и сдвига номеров кадров между камерами (вызывать под mat_lock).
        /// false - мало данных или ни один сдвиг не даёт согласованного времени (камеры не синхронны).
        /// </summary>
        bool estimate_offset(double tick_ms)
        {
            // период - медиана интервалов между соседними кадрами камеры 1
            var d = new List<double>();
            for (int k = 0; k < HIST - 1 && d.Count < 16; k++)
            {
                int i = (hist_pos[0] - 1 - k + 2 * HIST) % HIST;
                int j = (i - 1 + HIST) % HIST;
                if (hist_cnt[0][i] == 0 || hist_cnt[0][j] == 0) break;
                if (hist_cnt[0][i] - hist_cnt[0][j] != 1) break;
                d.Add((hist_t[0][i] - hist_t[0][j]) * tick_ms);
            }
            if (d.Count < 4) return false;
            d.Sort();
            period_ms_est = d[d.Count / 2];

            int last0 = (hist_pos[0] - 1 + HIST) % HIST;
            int last1 = (hist_pos[1] - 1 + HIST) % HIST;
            if (hist_cnt[0][last0] == 0 || hist_cnt[1][last1] == 0) return false;
            long o0 = hist_cnt[1][last1] - hist_cnt[0][last0];

            double best_med = double.MaxValue;
            long best_o = 0;
            var dts = new List<double>();
            for (long o = o0 - 3; o <= o0 + 3; o++)
            {
                dts.Clear();
                for (int k = 0; k < HIST && dts.Count < offset_window; k++)
                {
                    int i = (hist_pos[0] - 1 - k + 2 * HIST) % HIST;
                    long c1 = hist_cnt[0][i];
                    if (c1 == 0) break;
                    long t2;
                    if (!find_hist_t(1, c1 + o, out t2)) continue;   // парный кадр ещё не пришёл или уже вытеснен
                    double t1_ms = hist_t[0][i] * tick_ms - cam_latency_ms[0];
                    double t2_ms = t2 * tick_ms - cam_latency_ms[1];
                    dts.Add(Math.Abs(t2_ms - t1_ms));
                }
                if (dts.Count < offset_window / 2 + 1) continue;
                dts.Sort();
                double med = dts[dts.Count / 2];
                if (med < best_med) { best_med = med; best_o = o; }
            }
            if (best_med == double.MaxValue) return false;
            if (best_med > max_sync_period_frac * period_ms_est) return false;   // ни один сдвиг не подходит

            cnt_offset = best_o;
            if (cnt_offset_prev != long.MinValue && cnt_offset != cnt_offset_prev) cnt_offset_changes++;
            cnt_offset_prev = cnt_offset;
            return true;
        }

        /// <summary>
        /// Копирует в dst пару кадров одного импульса триггера: самый свежий кадр камеры 1, для которого
        /// уже пришёл кадр камеры 2 с номером N + cnt_offset. Если сдвиг пока не определён (запуск, нет синхронизации) -
        /// последние кадры камер, synced = false. Для одной камеры (или больше двух) - последние кадры.
        /// </summary>
        /// <param name="synced">true - кадры одного импульса, можно триангулировать</param>
        /// <returns>false, если у какой-то камеры ещё нет кадров</returns>
        bool take_synced_frames(Mat[] dst, long[] cnt_out, out double dt_ms, out bool synced)
        {
            dt_ms = 0;
            synced = false;
            double tick_ms = 1000.0 / System.Diagnostics.Stopwatch.Frequency;
            lock (mat_lock)
            {
                if (cams_num != 2 || !estimate_offset(tick_ms))
                {
                    for (int c = 0; c < cams_num; c++)
                    {
                        int last = (ring_pos[c] + RING - 1) % RING;
                        if (ring_mats[c][last] == null) return false;
                    }
                    for (int c = 0; c < cams_num; c++)
                    {
                        int last = (ring_pos[c] + RING - 1) % RING;
                        dst[c]?.Dispose();
                        dst[c] = ring_mats[c][last].Clone();
                        cnt_out[c] = ring_cnt[c][last];
                    }
                    if (cams_num == 2) sync_no_offset++;
                    synced = cams_num != 2;
                    return true;
                }

                int best_a = -1, best_b = -1;
                long best_c = long.MinValue;
                for (int a = 0; a < RING; a++)
                {
                    if (ring_mats[0][a] == null) continue;
                    long c1 = ring_cnt[0][a];
                    if (c1 <= best_c) continue;
                    for (int b = 0; b < RING; b++)
                    {
                        if (ring_mats[1][b] != null && ring_cnt[1][b] == c1 + cnt_offset)
                        {
                            best_a = a; best_b = b; best_c = c1;
                            break;
                        }
                    }
                }
                if (best_a < 0) return false;   // парные кадры уже вытеснены (очень долгий цикл)

                dst[0]?.Dispose();
                dst[0] = ring_mats[0][best_a].Clone();
                dst[1]?.Dispose();
                dst[1] = ring_mats[1][best_b].Clone();
                cnt_out[0] = ring_cnt[0][best_a];
                cnt_out[1] = ring_cnt[1][best_b];

                double signed = (ring_t[1][best_b] * tick_ms - cam_latency_ms[1]) - (ring_t[0][best_a] * tick_ms - cam_latency_ms[0]);
                dt_ms = Math.Abs(signed);
                // защита на время перестройки сдвига после потери кадра: кадры соседних импульсов отстоят почти на период
                synced = dt_ms <= max_sync_period_frac * period_ms_est;

                sync_n++;
                sync_sum_ms += dt_ms;
                sync_signed_sum_ms += signed;
                if (dt_ms > sync_max_ms) sync_max_ms = dt_ms;
                if (!synced) sync_bad++;
            }
            if (sync_print_every > 0 && sync_n >= sync_print_every)
            {
                Console.WriteLine("sync: пар " + sync_n + "; разница времени средн " + Math.Round(sync_sum_ms / sync_n, 2)
                    + " мс, макс " + Math.Round(sync_max_ms, 2) + " мс; cam2-cam1 средн " + Math.Round(sync_signed_sum_ms / sync_n, 2)
                    + " мс; период " + Math.Round(period_ms_est, 2) + " мс; сдвиг номеров " + cnt_offset
                    + " (смен " + cnt_offset_changes + "); отброшено " + sync_bad + "; без сдвига " + sync_no_offset
                    + (loop_n > 0 ? "; цикл средн " + Math.Round(loop_sum_ms / loop_n, 1) + " мс (" + Math.Round(1000.0 * loop_n / loop_sum_ms, 1) + " fps)" : ""));
                sync_n = 0; sync_bad = 0; sync_no_offset = 0; sync_sum_ms = 0; sync_max_ms = 0; sync_signed_sum_ms = 0;
                cnt_offset_changes = 0;
                loop_sum_ms = 0; loop_n = 0;
            }
            return true;
        }
        long[] frame_counter = new long[6];   // номер последнего кадра каждой камеры (меняется под mat_lock)
        /// <summary>сколько кадров усредняется при сохранении по клавише 's' (1 - сохранять один кадр, как раньше)</summary>
        int save_frames_n = 1;

        /// <summary>
        /// Код клавиши -> латинская строчная буква. При русской раскладке WaitKey возвращает кириллицу
        /// (с, ы, а, в, ц), и сравнение с 'c', 's'... не срабатывало. Учитываются Юникод и cp1251, а также заглавные.
        /// </summary>
        static int norm_key(int key)
        {
            if (key < 0) return key;
            key &= 0xFFFF;
            switch (key)
            {
                case 0x441: case 0x421: case 0xF1: case 0xD1: return 'c';   // с С
                case 0x44B: case 0x42B: case 0xFB: case 0xDB: return 's';   // ы Ы
                case 0x430: case 0x410: case 0xE0: case 0xC0: return 'f';   // а А
                case 0x432: case 0x412: case 0xE2: case 0xC2: return 'd';   // в В
                case 0x446: case 0x426: case 0xF6: case 0xD6: return 'w';   // ц Ц
            }
            if (key >= 'A' && key <= 'Z') return key + 32;
            return key;
        }
        /// <summary>true - инструменты ищутся перебором пар точек cam1-cam2 по геометрии инструмента (однозначно и при маркерах
        /// на одной эпиполярной линии); false - прежний find_tool по 3d-точкам comp_points_3d_not_matched</summary>
        bool use_tool_search = true;
        /// <summary>наибольшее расстояние между лучами камер для пары-кандидата, мм</summary>
        double stereo_max_gap = 1.0;
        /// <summary>сколько маркеров инструмента должно быть видно, чтобы определить позу (3 - минимум)</summary>
        int tool_min_pts = 3;

        /// <summary>в режиме калибровки 's' сохраняет пару, только если кадры синхронны и шаблон найден хотя бы на одной камере
        /// (кадры с шаблоном на одной камере нужны для калибровки этой камеры по краям; в стереокалибровку они не попадут)</summary>
        bool calib_save_only_found = true;

        /// <summary>рамка и надпись поверх кадра в режиме калибровки: зелёная - шаблон найден, жёлтая - найден, но кадры не синхронны, красная - не найден</summary>
        void draw_calib_status(Mat im, bool found, bool synced, int saved, string info)
        {
            if (im == null || im.IsEmpty) return;
            var col = !found ? new MCvScalar(0, 0, 255) : (synced ? new MCvScalar(0, 220, 0) : new MCvScalar(0, 220, 255));
            int th = Math.Max(10, im.Width / 80);
            CvInvoke.Rectangle(im, new Rectangle(0, 0, im.Width, im.Height), col, th);
            string txt = !found ? "NO PATTERN" : (synced ? "PATTERN OK" : "PATTERN OK, NOT SYNC");
            double fs = im.Width / 600.0;
            int lw = Math.Max(2, (int)(2 * fs));
            CvInvoke.PutText(im, txt, new System.Drawing.Point(2 * th, (int)(45 * fs) + th), FontFace.HersheySimplex, fs, col, lw);
            CvInvoke.PutText(im, "saved: " + saved, new System.Drawing.Point(2 * th, (int)(90 * fs) + th), FontFace.HersheySimplex, fs * 0.7, col, lw);
            // сколько кругов найдено из ожидаемых и чем упорядочена сетка (lines / homography / order failed)
            if (!string.IsNullOrEmpty(info))
                CvInvoke.PutText(im, info, new System.Drawing.Point(2 * th, (int)(130 * fs) + th), FontFace.HersheySimplex, fs * 0.7, col, lw);
        }
        Size chess_size = new Size(11, 8);
        float markSize = 18.37f;//18.37f;
        void capturingVideo(object sender, EventArgs e)
        {
            drawCameras((VideoCapture)sender);
        }
        void calib_cam()
        {
            Console.WriteLine("калибровка: поиск кругов " + (FindCircles.use_blackhat ? "black-hat" : "адаптивный порог")
                + ", упорядочивание " + (FindCircles.order_by_homography && FindCircles.order_hom_first ? "гомография" : "orderPoints"));
            var frms_1 = FrameLoader.loadImages_diff(@"cam1\cal141226_2", FrameType.Pattern, PatternType.Mesh);//
            if (frms_1 == null) Console.WriteLine("cam1: нет кадров в cam1\\cal141226_1");
            else
            {
                Console.WriteLine("cam1: кадров " + frms_1.Length);
                var cam1 = new CameraCV(frms_1, chess_size, markSize, null);
                cam1.save_camera("cam1_cal141226_2a.txt");
            }

            var frms_2 = FrameLoader.loadImages_diff(@"cam2\cal141226_2", FrameType.Pattern, PatternType.Mesh);//
            if (frms_2 == null) Console.WriteLine("cam2: нет кадров в cam2\\cal141226_1");
            else
            {
                Console.WriteLine("cam2: кадров " + frms_2.Length);
                var cam2 = new CameraCV(frms_2, chess_size, markSize, null);   // было frms_1 - cam2 калибровалась по кадрам cam1
                cam2.save_camera("cam2_cal141226_2a.txt");
            }
        }
        private void con_navig_sys()
        {

            //calib_cam();

            videoStart(cam1_ind, 0);
            videoStart(cam2_ind, 1);
            System.Timers.Timer timer = new System.Timers.Timer(10);

            _TCPserver1 = new TCPserver(62000);
            server_thread1 = new Thread(_TCPserver1.startServer);
            server_thread1.Start();

        }
        string cur_save_fold = "mark141226_2";
        int glob_im_coubter = 0;

        // ---------- вычитание фона ----------
        // 'f' - снять фон (усреднение fon_frames_n кадров каждой камеры), сохранить в папку fon и включить вычитание
        // 'd' - включить/выключить вычитание (состояние тоже сохраняется)
        // При запуске сохранённый фон загружается автоматически.
        /// <summary>вычитать фон из кадров перед поиском кругов</summary>
        bool fon_inited = false;
        /// <summary>сколько кадров усредняется при снятии фона</summary>
        int fon_frames_n = 10;
        /// <summary>расширение ярких областей фона, пикс (0 - без расширения): гасит края ярких предметов фона при небольших сдвигах и шуме MJPEG</summary>
        int fon_dilate_px = 2;
        string fon_folder = "fon";
        string fon_file(int i) => Path.Combine(fon_folder, "fon_cam" + (i + 1) + ".png");
        string fon_off_file => Path.Combine(fon_folder, "off.txt");
        volatile bool fon_size_warned = false;

        /// <summary>рабочая копия фона: исходный фон с расширением ярких областей</summary>
        Mat prep_fon(Mat raw)
        {
            var res = new Mat();
            if (fon_dilate_px > 0)
            {
                int k = 2 * fon_dilate_px + 1;
                // квадратное ядро k x k из единиц (без перечислений формы ядра - их имена отличаются между версиями Emgu)
                using (var kernel = new Mat(k, k, DepthType.Cv8U, 1))
                {
                    kernel.SetTo(new MCvScalar(1));
                    // default = постоянная граница со значением 0: для расширения (максимума) это безопасно
                    CvInvoke.Dilate(raw, res, kernel, new System.Drawing.Point(-1, -1), 1, default, new MCvScalar(0));
                }
            }
            else raw.CopyTo(res);
            return res;
        }

        void save_fon(Mat[] fon_raw)
        {
            try
            {
                Directory.CreateDirectory(fon_folder);
                for (int i = 0; i < fon_raw.Length; i++) CvInvoke.Imwrite(fon_file(i), fon_raw[i]);   // png - без потерь
                save_fon_state();
                Console.WriteLine("фон сохранён в папку " + Path.GetFullPath(fon_folder));
            }
            catch (Exception ex) { Console.WriteLine("фон не сохранён: " + ex.Message); }
        }

        void save_fon_state()
        {
            try
            {
                Directory.CreateDirectory(fon_folder);
                if (fon_inited) { if (File.Exists(fon_off_file)) File.Delete(fon_off_file); }
                else File.WriteAllText(fon_off_file, "вычитание фона выключено (клавиша d)");
            }
            catch (Exception ex) { Console.WriteLine("состояние фона не сохранено: " + ex.Message); }
        }

        /// <summary>загрузка сохранённого фона; false - фона нет (или не для всех камер)</summary>
        bool load_fon(Mat[] fon)
        {
            var loaded = new Mat[fon.Length];
            for (int i = 0; i < fon.Length; i++)
            {
                if (!File.Exists(fon_file(i))) { foreach (var m in loaded) m?.Dispose(); return false; }
                var raw = CvInvoke.Imread(fon_file(i), ImreadModes.Unchanged);
                if (raw.IsEmpty) { raw.Dispose(); foreach (var m in loaded) m?.Dispose(); return false; }
                loaded[i] = prep_fon(raw);
                raw.Dispose();
            }
            for (int i = 0; i < fon.Length; i++) { fon[i]?.Dispose(); fon[i] = loaded[i]; }
            fon_inited = !File.Exists(fon_off_file);
            Console.WriteLine("загружен фон из " + Path.GetFullPath(fon_folder) + "; вычитание " + (fon_inited ? "включено" : "выключено"));
            return true;
        }

        /// <summary>фон подходит к кадру (размер и формат совпадают)</summary>
        bool fon_matches(Mat frame, Mat fon)
        {
            bool ok = fon != null && !fon.IsEmpty && fon.Size == frame.Size
                && fon.NumberOfChannels == frame.NumberOfChannels && fon.Depth == frame.Depth;
            if (!ok && !fon_size_warned)
            {
                fon_size_warned = true;
                Console.WriteLine("фон не совпадает с кадром по размеру/формату - вычитание пропущено, снимите фон заново (f)");
            }
            return ok;
        }

        Point3d_GL[][] find_scene(Point3d_GL[] ps3d, ToolLibrary navig_tools)
        {
            if (ps3d == null) return null;
            if (ps3d.Length < 2) return null;

            var ps_tools = navig_tools.tools_ps(ps3d);

            //find_matrixes and send
            return ps_tools;
        }

        public void Run()
        {
            con_navig_sys();
            Console.WriteLine("клавиши (в окне камеры, любая раскладка): c - режим калибровки по шаблону, s - сохранить пару, f - снять фон, d - вкл/выкл вычитание фона, w - эталон инструментов, Esc - выход");
            var mats = new Mat[cams_num];
            var mats_show = new Mat[cams_num];
            var mats_find = new Mat[cams_num];
            var mats_fon = new Mat[cams_num];
            for (int i = 0; i < cams_num; i++)
            {
                CvInvoke.NamedWindow("cam" + i, WindowFlags.AutoSize);
                mats[i] = new Mat();
                mats_show[i] = new Mat();
                mats_find[i] = new Mat();
                mats_fon[i] = new Mat();
            }
            load_fon(mats_fon);

            // нумерация сохраняемых пар продолжается после уже сохранённых, чтобы перезапуск не перезаписывал кадры
            // (стереокалибровка сопоставляет кадры cam1 и cam2 по порядку, перезапись одной папки сбила бы пары)
            foreach (var cam in new[] { "cam1", "cam2" })
            {
                var dir = Path.Combine(cam, cur_save_fold);
                if (!Directory.Exists(dir)) continue;
                foreach (var f in Directory.GetFiles(dir, "*.png"))
                {
                    int num;
                    if (int.TryParse(Path.GetFileNameWithoutExtension(f), out num) && num + 1 > glob_im_coubter) glob_im_coubter = num + 1;
                }
            }
            if (glob_im_coubter > 0) Console.WriteLine("в " + cur_save_fold + " уже есть кадры, нумерация продолжается с " + glob_im_coubter);

            // накопление кадров для снятия фона (клавиша 'f')
            bool fon_active = false;
            int fon_iters = 0;
            var fon_acc = new Mat[cams_num];
            var fon_cnt = new int[cams_num];
            var fon_last_counter = new long[cams_num];

            // накопление кадров для усреднённого сохранения (клавиша 's')
            bool burst_active = false;
            int burst_iters = 0;
            var burst_acc = new Mat[cams_num];
            var burst_cnt = new int[cams_num];
            var burst_last_counter = new long[cams_num];
            var burst_ps_first = new System.Drawing.PointF[cams_num][];
            var burst_ps_last = new System.Drawing.PointF[cams_num][];
            var cur_counter = new long[cams_num];

            bool calibr_board = false;   // переключается клавишей 'c'

            bool debug = false;   // true - в окнах показываются найденные контуры (медленнее)
            var mats_disp = new Mat[cams_num];
            for (int i = 0; i < cams_num; i++) mats_disp[i] = new Mat();

            while (true)
            {
                long t_loop0 = System.Diagnostics.Stopwatch.GetTimestamp();
                var ps_all_2d = new System.Drawing.PointF[cams_num][];
                var pattern_found = new bool[cams_num];
                var pattern_info = new string[cams_num];
                // оба кадра берутся сразу и с ближайшим временем, до обработки:
                // раньше вторая камера копировалась после поиска кругов на первой и была новее на несколько кадров
                double pair_dt_ms;
                bool pair_synced;
                bool pair_ok = take_synced_frames(mats_show, cur_counter, out pair_dt_ms, out pair_synced);
                pair_synced = pair_ok && pair_synced;
                // кадры двух камер обрабатываются параллельно (поиск кругов - самая долгая часть цикла)
                System.Threading.Tasks.Parallel.For(0, cams_num, i =>
                {
                    bool has_frame = pair_ok;
                    if (has_frame)
                    {
                        // накопление фона - по исходным кадрам, только новые кадры камеры
                        if (fon_active && fon_cnt[i] < fon_frames_n && cur_counter[i] != fon_last_counter[i])
                        {
                            fon_last_counter[i] = cur_counter[i];
                            var f32 = new Mat();
                            mats_show[i].ConvertTo(f32, DepthType.Cv32F);
                            if (fon_cnt[i] == 0) fon_acc[i] = f32;
                            else { CvInvoke.Add(fon_acc[i], f32, fon_acc[i]); f32.Dispose(); }
                            fon_cnt[i]++;
                        }

                        // mats - исходный кадр без вычитания фона (сохраняется по 's')
                        mats[i]?.Dispose();
                        mats[i] = mats_show[i].Clone();

                        // вычитание с насыщением: где кадр темнее фона - 0
                        // при калибровке по шаблону фон не вычитается: шаблон движется, вычитание его портит
                        if (fon_inited && !calibr_board && fon_matches(mats_show[i], mats_fon[i]))
                            CvInvoke.Subtract(mats_show[i], mats_fon[i], mats_show[i]);

                        mats_find[i]?.Dispose();
                        if (calibr_board)
                        {
                            mats_find[i] = FindCircles.findCircles_v3(mats_show[i], ref ps_all_2d[i], chess_size, true, true);
                            // шаблон найден и упорядочен; иначе findCircles_v3 оставляет null или массив нулей
                            var pc = ps_all_2d[i];
                            int plen = chess_size.Width * chess_size.Height;
                            pattern_found[i] = pc != null && pc.Length == plen && !(pc[0].IsEmpty && pc[plen - 1].IsEmpty);
                            pattern_info[i] = "circles " + FindCircles.last_cents_count + "/" + plen + ", " + FindCircles.last_order_status;
                        }

                        else if (FindCircles.use_marker_finder)
                        {
                            // маркеры: top-hat + несколько порогов + эллипс по краю (FindCircles.findMarkers)
                            float[] mk_r;
                            System.Drawing.PointF[][] mk_e;
                            var mk = FindCircles.findMarkers(mats_show[i], out mk_r, out mk_e);
                            // поправка: проекция центра шара вместо центра эллипса (нужна калибровка камеры)
                            if (FindCircles.marker_sphere_correction && stereo_cam != null && stereo_cam.cameraCVs != null && i < stereo_cam.cameraCVs.Length)
                            {
                                for (int k = 0; k < mk.Length; k++)
                                {
                                    var sc = stereo_cam.cameraCVs[i].sphere_centre_px(mk_e[k]);
                                    if (!sc.HasValue) continue;
                                    double sh = Math.Sqrt((sc.Value.X - mk[k].X) * (sc.Value.X - mk[k].X) + (sc.Value.Y - mk[k].Y) * (sc.Value.Y - mk[k].Y));
                                    if (sh < 2.0) mk[k] = sc.Value;   // поправка - доли пикселя; большой сдвиг - сбой подгонки, оставляем центр эллипса
                                }
                            }
                            ps_all_2d[i] = mk;
                            mats_find[i] = debug ? FindCircles.drawMarkers(mats_show[i], ps_all_2d[i], mk_r) : mats_show[i].Clone();
                        }
                        else
                        {
                            if (debug)
                            {
                                mats_find[i] = FindCircles.findCircles_v3(mats_show[i], ref ps_all_2d[i], chess_size, false, false);
                            }
                            else
                            {
                                FindCircles.findCircles_v3(mats_show[i], ref ps_all_2d[i], chess_size, false, false); mats_find[i] = mats_show[i].Clone();
                            }

                        }

                        // усреднённое сохранение: берём только новые кадры камеры
                        if (burst_active && burst_cnt[i] < save_frames_n && cur_counter[i] != burst_last_counter[i])
                        {
                            burst_last_counter[i] = cur_counter[i];
                            var f32 = new Mat();
                            mats[i].ConvertTo(f32, DepthType.Cv32F);
                            if (burst_cnt[i] == 0)
                            {
                                burst_acc[i] = f32;
                                burst_ps_first[i] = ps_all_2d[i] == null ? null : (System.Drawing.PointF[])ps_all_2d[i].Clone();
                            }
                            else
                            {
                                CvInvoke.Add(burst_acc[i], f32, burst_acc[i]);
                                f32.Dispose();
                            }
                            burst_ps_last[i] = ps_all_2d[i] == null ? null : (System.Drawing.PointF[])ps_all_2d[i].Clone();
                            burst_cnt[i]++;
                        }
                    }

                });

                tools_meas_cur = null;
                if (!calibr_board)
                {
                    // кадры не одновременные - точки не триангулируем, инструмент в этом цикле считается не найденным
                    Point3d_GL[]? ps3d = null;
                    List<StereoCamera.StereoCand>? cands = null;
                    if (pair_synced)
                    {
                        if (use_tool_search)
                        {
                            // все пары лучей, которые могут быть одним маркером; выбор пар - по геометрии инструмента
                            cands = stereo_cam.stereo_candidates(ps_all_2d[0], ps_all_2d[1], stereo_max_gap);
                            ps3d = cands.Select(c => c.p).ToArray();
                        }
                        else ps3d = stereo_cam.comp_points_3d_not_matched(ps_all_2d[0], ps_all_2d[1]);
                    }
                    var msg = new StringBuilder();
                    tools_meas_cur = new Point3d_GL[navig_tools.Tools.Count][];
                    int tool_i = 0;
                    // все инструменты сразу: точки достаются инструменту, который объясняет больше маркеров
                    var tool_res = (use_tool_search && cands != null) ? resolve_tools(cands) : null;

                    foreach (var tool in navig_tools.Tools)
                    {
                        Point3d_GL[]? meas = null;
                        Matrix<double>? M = null; double rms = -1;
                        if (use_tool_search)
                        {
                            if (tool_res != null && tool_res.TryGetValue(tool_i, out var tr))
                            {
                                M = tr.M;
                                rms = tr.rms;
                                meas = tr.part.Where(p => p.exist).ToArray();
                                // для эталона ('w') нужны все маркеры инструмента
                                if (tr.part.All(p => p.exist)) tools_meas_cur[tool_i] = tr.part;
                            }
                        }
                        else
                        {
                            meas = (ps3d != null && ps3d.Length >= 3) ? tool.find_tool(ps3d) : null;
                            tools_meas_cur[tool_i] = meas;   // точки инструмента в этом кадре (для 'w')
                            if (meas != null)
                            {
                                M = tool.FitPose(meas, out rms);
                                if (rms > tool.Err) M = null;      // точки сопоставлены неверно — инструмент не принимаем
                            }
                        }
                        tool_i++;

                        if (M != null && meas != null)
                        {
                            draw_3d_ps(meas, ref mats_find, 255, 0, 0, 2);
                            draw_tool_frame(M, mats_find, tool.Ind);
                        }
                        msg.Append(PoseLine(frame_id, tool.Ind, M, rms));
                    }

                    if (_TCPserver1.connected) _TCPserver1.pushBuffer(msg.ToString());
                    frame_id++;

                    var ps_all = find_scene(ps3d, navig_tools);
                    if (ps_all != null)
                    {
                        if (ps_all.Length > 0)
                        {
                            draw_3d_ps(ps_all[0], ref mats_find, 255, 0, 0, 2);
                        }
                    }
                }


                if (burst_active)
                {
                    burst_iters++;
                    bool burst_done = true;
                    for (int i = 0; i < cams_num; i++) burst_done &= burst_cnt[i] >= save_frames_n;
                    if (burst_done)
                    {
                        var avg = new Mat[cams_num];
                        for (int i = 0; i < cams_num; i++)
                        {
                            avg[i] = new Mat();
                            burst_acc[i].ConvertTo(avg[i], DepthType.Cv8U, 1.0 / burst_cnt[i]);
                            burst_acc[i].Dispose();
                            // сдвиг шаблона за время накопления: если заметно больше ~0.1 пикс, шаблон или камера двигались
                            Console.WriteLine("cam" + (i + 1) + ": усреднено кадров " + burst_cnt[i] + "; " + burst_shift(burst_ps_first[i], burst_ps_last[i]));
                        }
                        UtilOpenCV.saveImage(avg[0], cams_num > 1 ? avg[1] : null, glob_im_coubter.ToString(), cur_save_fold);
                        glob_im_coubter++;
                        for (int i = 0; i < cams_num; i++) avg[i].Dispose();
                        burst_active = false;
                    }
                    else if (burst_iters > 100 * save_frames_n)
                    {
                        Console.WriteLine("сохранение отменено: камеры не выдали " + save_frames_n + " новых кадров");
                        for (int i = 0; i < cams_num; i++) burst_acc[i]?.Dispose();
                        burst_active = false;
                    }
                }

                if (fon_active)
                {
                    fon_iters++;
                    bool fon_done = true;
                    for (int i = 0; i < cams_num; i++) fon_done &= fon_cnt[i] >= fon_frames_n;
                    if (fon_done)
                    {
                        var fon_raw = new Mat[cams_num];
                        for (int i = 0; i < cams_num; i++)
                        {
                            fon_raw[i] = new Mat();
                            fon_acc[i].ConvertTo(fon_raw[i], DepthType.Cv8U, 1.0 / fon_cnt[i]);
                            fon_acc[i].Dispose();
                            fon_acc[i] = null;
                            mats_fon[i]?.Dispose();
                            mats_fon[i] = prep_fon(fon_raw[i]);
                        }
                        fon_inited = true;
                        fon_size_warned = false;
                        save_fon(fon_raw);
                        for (int i = 0; i < cams_num; i++) fon_raw[i].Dispose();
                        fon_active = false;
                        Console.WriteLine("фон снят (" + fon_frames_n + " кадров), вычитание включено");
                    }
                    else if (fon_iters > 100 * fon_frames_n)
                    {
                        Console.WriteLine("снятие фона отменено: камеры не выдали " + fon_frames_n + " новых кадров");
                        for (int i = 0; i < cams_num; i++) { fon_acc[i]?.Dispose(); fon_acc[i] = null; }
                        fon_active = false;
                    }
                }

                for (int i = 0; i < cams_num; i++)
                {
                    if (mats_find[i] != null && !mats_find[i].IsEmpty)
                    {
                        if (calibr_board) draw_calib_status(mats_find[i], pattern_found[i], pair_synced, glob_im_coubter, pattern_info[i]);

                        if (display_scale > 0 && display_scale < 1)
                        {
                            CvInvoke.Resize(mats_find[i], mats_disp[i], Size.Empty, display_scale, display_scale, Inter.Area);
                            CvInvoke.Imshow("cam" + i, mats_disp[i]);
                        }
                        else
                        {
                            CvInvoke.Imshow("cam" + i, mats_find[i]);
                        }

                        // mats_show[i].Dispose();
                    }
                }

                //send
                int key = norm_key(CvInvoke.WaitKey(1));
                loop_sum_ms += (System.Diagnostics.Stopwatch.GetTimestamp() - t_loop0) * 1000.0 / System.Diagnostics.Stopwatch.Frequency;
                loop_n++;
                if (key == 's')
                {
                    Console.WriteLine("s_pressed");
                    bool any_found = pattern_found.Any(f => f);
                    if (calibr_board && calib_save_only_found && !(pair_synced && any_found))
                    {
                        var why = new StringBuilder("пара не сохранена:");
                        if (!any_found) why.Append(" шаблон не найден ни на одной камере;");
                        if (!pair_synced) why.Append(" кадры камер не синхронны;");
                        Console.WriteLine(why.ToString());
                    }
                    else if (save_frames_n <= 1)
                    {
                        UtilOpenCV.saveImage(mats[0], mats[1], glob_im_coubter.ToString(), cur_save_fold);
                        Console.WriteLine("сохранена пара " + glob_im_coubter + " в " + cur_save_fold
                            + (calibr_board ? (pattern_found.All(f => f) ? " (шаблон на обеих камерах - пойдёт и в стерео)" : " (шаблон только на одной камере - только для её калибровки)") : ""));
                        glob_im_coubter++;
                    }
                    else if (!burst_active)
                    {
                        // начинаем накопление save_frames_n кадров с каждой камеры; сохранение - когда наберутся
                        burst_active = true;
                        burst_iters = 0;
                        for (int i = 0; i < cams_num; i++)
                        {
                            burst_cnt[i] = 0;
                            burst_acc[i] = null;
                            burst_last_counter[i] = cur_counter[i];
                            burst_ps_first[i] = null;
                            burst_ps_last[i] = null;
                        }
                        Console.WriteLine("накопление " + save_frames_n + " кадров, не двигайте шаблон...");
                    }
                }
                else if (key == 'c')
                {
                    calibr_board = !calibr_board;
                    Console.WriteLine("режим калибровки по шаблону " + (calibr_board ? "включён (фон не вычитается)" : "выключен"));
                }
                else if (key == 'f')
                {
                    // снять фон: в поле зрения не должно быть маркеров, подсветка работает как обычно
                    if (!fon_active)
                    {
                        fon_active = true;
                        fon_iters = 0;
                        for (int i = 0; i < cams_num; i++)
                        {
                            fon_cnt[i] = 0;
                            fon_acc[i]?.Dispose();
                            fon_acc[i] = null;
                            fon_last_counter[i] = cur_counter[i];
                        }
                        Console.WriteLine("снятие фона: " + fon_frames_n + " кадров, уберите маркеры из поля зрения...");
                    }
                }
                else if (key == 'd')
                {
                    if (mats_fon[0] == null || mats_fon[0].IsEmpty)
                    {
                        Console.WriteLine("фон ещё не снят - нажмите f");
                    }
                    else
                    {
                        fon_inited = !fon_inited;
                        fon_size_warned = false;
                        save_fon_state();
                        Console.WriteLine("вычитание фона " + (fon_inited ? "включено" : "выключено"));
                    }
                }
                if (key == 'w')
                {
                    // эталон инструментов = их точки, найденные в текущем кадре
                    Console.WriteLine("w_pressed");
                    set_tools_reference(tools_meas_cur);
                }
                if (key == 27) break;  // Esc — выход
            }

            foreach (var c in videoCaptures) { c?.Stop(); c?.Dispose(); }
            CvInvoke.DestroyAllWindows();
        }
        int tool_ambiguous_count = 0;

        /// <summary>
        /// Распределение точек между инструментами.
        /// 1) Каждый инструмент ищется отдельно по всем точкам; инструменты упорядочиваются: больше найденных маркеров, меньше ошибка позы.
        /// 2) По этому порядку инструмент забирает свои точки; если часть уже занята, он ищется заново на свободных.
        /// 3) Неоднозначность: если другой инструмент ложится на те же точки с тем же числом маркеров и сравнимой ошибкой
        ///    (например, видны только общие для двух инструментов угловые маркеры), инструмент не выдаётся - лучше пропуск, чем подмена.
        /// </summary>
        Dictionary<int, (Point3d_GL[] part, Matrix<double> M, double rms)> resolve_tools(List<StereoCamera.StereoCand> cands)
        {
            var res = new Dictionary<int, (Point3d_GL[] part, Matrix<double> M, double rms)>();
            var tools = navig_tools.Tools;
            var empty = new HashSet<int>();
            var order = new List<(int t, int n, double rms)>();
            for (int t = 0; t < tools.Count; t++)
            {
                int[] ci0;
                var part0 = tools[t].find_tool_search(cands, empty, empty, tool_min_pts, out ci0);
                if (part0 == null) continue;
                double rms0;
                var M0 = tools[t].FitPoseSubset(part0, out rms0);
                if (M0 == null || rms0 > tools[t].Err) continue;
                order.Add((t, part0.Count(p => p.exist), rms0));
            }
            order.Sort((a, b) => a.n != b.n ? b.n.CompareTo(a.n) : a.rms.CompareTo(b.rms));

            var used1 = new HashSet<int>();
            var used2 = new HashSet<int>();
            foreach (var o in order)
            {
                var tool = tools[o.t];
                int[] ci;
                var part = tool.find_tool_search(cands, used1, used2, tool_min_pts, out ci);
                if (part == null) continue;
                double rms;
                var M = tool.FitPoseSubset(part, out rms);
                if (M == null || rms > tool.Err) continue;
                int n = part.Count(p => p.exist);

                var sub = new List<StereoCamera.StereoCand>();
                for (int k = 0; k < ci.Length; k++) if (ci[k] >= 0) sub.Add(cands[ci[k]]);
                bool amb = false;
                for (int u = 0; u < tools.Count && !amb; u++)
                {
                    if (u == o.t) continue;
                    int[] cu;
                    var pu = tools[u].find_tool_search(sub, empty, empty, n, out cu);
                    if (pu == null) continue;
                    double ru;
                    var Mu = tools[u].FitPoseSubset(pu, out ru);
                    if (Mu != null && ru <= tools[u].Err && ru < Math.Max(2 * rms, rms + 0.1)) amb = true;
                }
                if (amb)
                {
                    if (tool_ambiguous_count++ % 30 == 0)
                        Console.WriteLine("tool " + tool.Ind + ": видны только маркеры, общие с другим инструментом (" + n + " шт.) - инструмент не выдан");
                    continue;
                }

                for (int k = 0; k < ci.Length; k++)
                    if (ci[k] >= 0) { used1.Add(cands[ci[k]].i); used2.Add(cands[ci[k]].j); }
                res[o.t] = (part, M, rms);
            }
            return res;
        }

        /// <summary>точки каждого инструмента, найденные в последнем кадре (null - не найден)</summary>
        Point3d_GL[][] tools_meas_cur;
        string tools_file = "tools_navig.json";

        /// <summary>
        /// Для каждого видимого сейчас инструмента эталонные точки заменяются найденными в текущем кадре
        /// (в том же порядке и в той же локальной системе: начало - точка 0, ось X - на точку 1).
        /// Перед перезаписью tools_navig.json сохраняется резервная копия.
        /// </summary>
        void set_tools_reference(Point3d_GL[][] meas_tools)
        {
            if (meas_tools == null)
            {
                Console.WriteLine("эталон не изменён: инструменты сейчас не ищутся");
                return;
            }
            int n_set = 0;
            for (int t = 0; t < navig_tools.Tools.Count; t++)
            {
                var tool = navig_tools.Tools[t];
                var meas = t < meas_tools.Length ? meas_tools[t] : null;
                if (meas == null || meas.Length != tool.Points.Length || meas.Length < 3)
                {
                    Console.WriteLine("tool " + tool.Ind + ": не виден, эталон не изменён");
                    continue;
                }

                var old_local = tool.Local;
                var new_local = Point3d_GL.ToLocal(meas);

                // насколько изменились расстояния между точками (для контроля)
                double max_diff = 0;
                for (int i = 0; i < new_local.Length; i++)
                {
                    for (int j = i + 1; j < new_local.Length; j++)
                    {
                        double d_old = (old_local[i] - old_local[j]).magnitude();
                        double d_new = (new_local[i] - new_local[j]).magnitude();
                        max_diff = Math.Max(max_diff, Math.Abs(d_new - d_old));
                    }
                }

                tool.Points = ToolLibrary.ToArr(new_local);
                tool.comp_charachter_dists();
                Console.WriteLine("tool " + tool.Ind + ": новый эталон, расстояния между точками изменились до " + Math.Round(max_diff, 3) + " мм");
                n_set++;
            }

            if (n_set == 0) return;
            try
            {
                if (File.Exists(tools_file))
                {
                    var backup = Path.GetFileNameWithoutExtension(tools_file) + "_backup_" + DateTime.Now.ToString("yyyyMMdd_HHmmss") + Path.GetExtension(tools_file);
                    File.Copy(tools_file, backup, true);
                    Console.WriteLine("старый эталон сохранён в " + backup);
                }
                navig_tools.Save(tools_file);
                Console.WriteLine(tools_file + " сохранён");
            }
            catch (Exception ex)
            {
                Console.WriteLine("ошибка сохранения " + tools_file + ": " + ex.Message);
            }
        }

        /// <summary>смещение центров шаблона между первым и последним кадром накопления, пикс</summary>
        static string burst_shift(System.Drawing.PointF[] first, System.Drawing.PointF[] last)
        {
            if (first == null || last == null || first.Length == 0 || first.Length != last.Length) return "шаблон не найден";
            if ((first[0].IsEmpty && first[first.Length - 1].IsEmpty) || (last[0].IsEmpty && last[last.Length - 1].IsEmpty)) return "шаблон не найден";
            double s = 0, max = 0;
            for (int k = 0; k < first.Length; k++)
            {
                double dx = last[k].X - first[k].X;
                double dy = last[k].Y - first[k].Y;
                double d = Math.Sqrt(dx * dx + dy * dy);
                s += d * d;
                if (d > max) max = d;
            }
            return "сдвиг шаблона rms " + Math.Round(Math.Sqrt(s / first.Length), 3) + " max " + Math.Round(max, 3) + " пикс";
        }

        long frame_id = 0;   // поле класса

        static string PoseLine(long frame, int ind, Matrix<double>? M, double rms)
        {
            var ci = System.Globalization.CultureInfo.InvariantCulture;
            if (M == null) return $"P;{frame};{ind};0\n";                 // инструмент не виден
            var sb = new StringBuilder($"P;{frame};{ind};1;{rms.ToString("F3", ci)}");
            for (int r = 0; r < 3; r++)
                for (int c = 0; c < 4; c++)
                    sb.Append(';').Append(M[r, c].ToString(r < 3 && c < 3 ? "F6" : "F3", ci));
            return sb.Append('\n').ToString();
        }
        void draw_3d_ps(Point3d_GL[] ps3d, ref Mat[] mats_find, int r, int g, int b, int size, bool text = true)
        {
            if (ps3d != null && ps3d.Length > 0 && stereo_cam.R != null)
            {
                var cs0 = new Matrix<double>(new double[4, 4] { { 1, 0, 0, 0 }, { 0, 1, 0, 0 }, { 0, 0, 1, 0 }, { 0, 0, 0, 1 } });
                var pr0 = stereo_cam.cameraCVs[0].project_world(ps3d, cs0);
                var pr1 = stereo_cam.cameraCVs[1].project_world(ps3d, cs0 * stereo_cam.R);
                if (pr0.Length > 0) UtilOpenCV.drawPointsF(mats_find[0], pr0, r, g, b, size, text);
                if (pr1.Length > 0) UtilOpenCV.drawPointsF(mats_find[1], pr1, r, g, b, size, text);

            }
        }
        void draw_tool_frame(Matrix<double> M, Mat[] mats, int ind, double len = 40)
        {
            if (stereo_cam.R == null) return;
            var axes = new[] { new Point3d_GL(0, 0, 0), new Point3d_GL(len, 0, 0),
                       new Point3d_GL(0, len, 0), new Point3d_GL(0, 0, len) }
                       .Select(p => ToolDef.Transform(M, p)).ToArray();

            var cs0 = new Matrix<double>(new double[4, 4] { { 1, 0, 0, 0 }, { 0, 1, 0, 0 }, { 0, 0, 1, 0 }, { 0, 0, 0, 1 } });
            var pr = new[] { stereo_cam.cameraCVs[0].project_world(axes, cs0),
                     stereo_cam.cameraCVs[1].project_world(axes, cs0 * stereo_cam.R) };
            var col = new[] { new MCvScalar(0, 0, 255), new MCvScalar(0, 255, 0), new MCvScalar(255, 0, 0) }; // X красная, Y зелёная, Z синяя (BGR)

            for (int i = 0; i < 2; i++)
            {
                if (pr[i].Length < 4 || mats[i] == null || mats[i].IsEmpty) continue;
                var o = Point.Round(pr[i][0]);
                for (int a = 1; a <= 3; a++) CvInvoke.Line(mats[i], o, Point.Round(pr[i][a]), col[a - 1], 2);
                CvInvoke.PutText(mats[i], "T" + ind, new Point(o.X + 6, o.Y - 6),
                                 FontFace.HersheySimplex, 0.6, new MCvScalar(255, 255, 0), 2);
            }
        }
        private void timer_navig_processing_Tick(object sender, EventArgs e)
        {
            //var ps3d = navig_system.navigation_processing_get_points3d_3cam(navig_system.points2d_cams[0], navig_system.points2d_cams[1], navig_system.points2d_cams[2]);    //navyg_sys_info(camera_only)
            //navig_system.navigation_processing_get_scene(ps3d, true);
        }

    }

}