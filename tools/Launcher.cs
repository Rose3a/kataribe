// ZIP 直下の kataribe.exe。初回セットアップ（tools\setup.ps1）を済ませてから editor\kataribe.exe を開く。
// tools\build_portable_zip.ps1 が csc（/target:winexe）でビルドする。csc は .NET Framework 4 付属のもの（C# 5）。
// まず窓を出さずに setup.ps1 -Quick（済んだセットアップの確認だけ）を動かし、
// 初回・フォルダの移動・追加のインストールなどで何か入れる必要があるときだけ、進み具合の見える窓で動かし直す。
// 確認とエディタの起動には数秒〜十数秒かかるので、その間は小さな起動画面（Splash）を出し、
// エディタの窓が表示されたら閉じる。
using System;
using System.Drawing;
using System.IO;
using System.Diagnostics;
using System.Threading;
using System.Windows.Forms;

class Splash : Form {
 readonly Label status;
 public Splash() {
  Text = "kataribe";
  FormBorderStyle = FormBorderStyle.None;
  StartPosition = FormStartPosition.CenterScreen;
  ShowInTaskbar = true;
  BackColor = Color.White;
  ClientSize = new Size(380, 132);
  Font = new Font("Yu Gothic UI", 10f);
  try { Icon = Icon.ExtractAssociatedIcon(Application.ExecutablePath); } catch { }
  var title = new Label();
  title.Text = "kataribe";
  title.Font = new Font("Yu Gothic UI", 16f, FontStyle.Bold);
  title.ForeColor = Color.FromArgb(40, 40, 40);
  title.AutoSize = true;
  title.Location = new Point(24, 18);
  status = new Label();
  status.Text = "起動しています…";
  status.ForeColor = Color.FromArgb(90, 90, 90);
  status.AutoSize = false;
  status.Size = new Size(332, 24);
  status.Location = new Point(24, 62);
  var bar = new ProgressBar();
  bar.Style = ProgressBarStyle.Marquee;
  bar.MarqueeAnimationSpeed = 30;
  bar.Size = new Size(332, 10);
  bar.Location = new Point(24, 98);
  Controls.Add(title);
  Controls.Add(status);
  Controls.Add(bar);
 }
 protected override void OnPaint(PaintEventArgs e) {
  base.OnPaint(e);
  using (var pen = new Pen(Color.FromArgb(200, 200, 200))) e.Graphics.DrawRectangle(pen, 0, 0, ClientSize.Width - 1, ClientSize.Height - 1);
 }
 // 以下は作業スレッドから呼ぶ
 void OnUi(Action action) {
  try { if (IsHandleCreated && !IsDisposed) Invoke(action); } catch (ObjectDisposedException) { } catch (InvalidOperationException) { }
 }
 public void SetStatus(string text) { OnUi(delegate { status.Text = text; }); }
 public void HideWindow() { OnUi(delegate { Hide(); }); }
 public void ShowWindow() { OnUi(delegate { Show(); }); }
 public void CloseWindow() { OnUi(delegate { Close(); }); }
}

class Launcher {
 const string Title = "kataribe";
 static int RunSetup(string box, bool visible) {
  var setup = new ProcessStartInfo("powershell.exe", "-NoProfile -ExecutionPolicy Bypass -File \"" + Path.Combine(box,"tools","setup.ps1") + "\"" + (visible ? "" : " -Quick"));
  setup.UseShellExecute=false; setup.WorkingDirectory=box; setup.CreateNoWindow=!visible;
  using (var process = Process.Start(setup)) { process.WaitForExit(); return process.ExitCode; }
 }

 // エディタの窓が見えるまで待つ（最大 90 秒）。先に終わった・見つからないときもそこで抜ける。
 static void WaitForWindow(Process process) {
  var limit = DateTime.UtcNow.AddSeconds(90);
  while (DateTime.UtcNow < limit) {
   try {
    if (process.HasExited) return;
    process.Refresh();
    if (process.MainWindowHandle != IntPtr.Zero) return;
   } catch (InvalidOperationException) { return; }
   Thread.Sleep(100);
  }
 }

 // Fast native check (C# 5) for already-completed setups so normal launches avoid spawning
 // PowerShell + WMI + Python (~3-8s). Returns false whenever setup.ps1 should verify/repair.
 static bool FastSetupReady(string box) {
  try {
   string local = Path.Combine(box, ".local");
   string setupJson = Path.Combine(local, "setup.json");
   string python = Path.Combine(local, "venv", "Scripts", "python.exe");
   if (!File.Exists(setupJson) || !File.Exists(python)) return false;
   string prebuilt = Path.Combine(box, "editor", "kataribe.exe");
   string asset = Path.Combine(box, "voicevox-editor", "node_modules", "@quasar", "extras", "material-icons", "material-icons.css");
   if (!File.Exists(prebuilt) && !File.Exists(asset)) return false;
   string text = File.ReadAllText(setupJson);
   string normBox = box.TrimEnd('\\', '/').Replace("\\", "\\\\");
   if (text.IndexOf("\"setup-v2\"", StringComparison.OrdinalIgnoreCase) < 0) return false;
   if (text.IndexOf(normBox, StringComparison.OrdinalIgnoreCase) < 0) return false;
   if (text.IndexOf("\"watermarkReady\": true", StringComparison.OrdinalIgnoreCase) < 0
       && text.IndexOf("\"watermarkReady\":true", StringComparison.OrdinalIgnoreCase) < 0) return false;
   string comp = Path.Combine(local, "components.json");
   if (File.Exists(comp)) {
    string ct = File.ReadAllText(comp);
    if (ct.IndexOf("\"removed\": true", StringComparison.OrdinalIgnoreCase) >= 0
        || ct.IndexOf("\"removed\":true", StringComparison.OrdinalIgnoreCase) >= 0) return true;
   }
   string sp = Path.Combine(local, "venv", "Lib", "site-packages");
   if (!Directory.Exists(Path.Combine(sp, "fugashi"))
       || !Directory.Exists(Path.Combine(sp, "unidic_lite"))
       || !Directory.Exists(Path.Combine(sp, "silentcipher"))) return false;
   return true;
  } catch { return false; }
 }

 // 起動画面の裏で動く本体。失敗したときは error に案内を入れて 1 を返す（表示は Main が画面を閉じてから）。
 static int Start(string box, Splash splash, out string error) {
  error = null;
  splash.SetStatus("セットアップを確認しています…");
  int code = FastSetupReady(box) ? 0 : (
   File.Exists(Path.Combine(box,".local","setup.json")) && File.Exists(Path.Combine(box,".local","venv","Scripts","python.exe"))
    ? RunSetup(box, false) : 1);
  if (code != 0) {
   // 進み具合はセットアップの窓に出るので、その間は起動画面をしまう
   splash.HideWindow();
   code = RunSetup(box, true);
   splash.ShowWindow();
  }
  if (code != 0) {
   error = "セットアップに失敗しました。\n\n詳しくは logs\\first-setup.log を確認してください。setup.bat を実行すると再セットアップできます。";
   return 1;
  }
  string editor = null;
  foreach (var candidate in new[] {
   Path.Combine(box,"editor","kataribe.exe"),
   Path.Combine(box,"voicevox-editor","dist_electron","win-unpacked","kataribe.exe")
  }) if (File.Exists(candidate)) { editor = candidate; break; }
  splash.SetStatus("エディタを起動しています…");
  if (editor != null) {
   var start = new ProcessStartInfo(editor);
   start.WorkingDirectory = Path.GetDirectoryName(editor); start.UseShellExecute=false;
   using (var process = Process.Start(start)) { WaitForWindow(process); }
  } else {
   string browser = Path.Combine(box,"open_browser.bat");
   if (!File.Exists(browser)) throw new FileNotFoundException("editor\\kataribe.exe が見つかりません", browser);
   var start = new ProcessStartInfo(browser);
   start.WorkingDirectory = box; start.UseShellExecute=true;
   using (Process.Start(start)) { }
  }
  return 0;
 }

 [STAThread]
 static int Main(string[] args) {
  string box = AppDomain.CurrentDomain.BaseDirectory;
  bool acquired = false;
  using (var mutex = new Mutex(false, "Local\\IrodoriBox-" + box.ToLowerInvariant().GetHashCode().ToString("X"))) {
   try {
    try { acquired = mutex.WaitOne(0); } catch (AbandonedMutexException) { acquired = true; }
    if (!acquired) return 0;
    if (!File.Exists(Path.Combine(box,"tools","setup.ps1"))) {
     MessageBox.Show("tools\\setup.ps1 が見つかりません。ZIP をすべて展開したフォルダの kataribe.exe から起動してください。", Title, MessageBoxButtons.OK, MessageBoxIcon.Error);
     return 1;
    }
    Application.EnableVisualStyles();
    Application.SetCompatibleTextRenderingDefault(false);
    var splash = new Splash();
    int result = 0;
    string error = null;
    var worker = new Thread(delegate () {
     try { result = Start(box, splash, out error); }
     catch (Exception ex) { error = "起動できませんでした。\n\n" + ex.Message; result = 1; }
     finally { splash.CloseWindow(); }
    });
    worker.IsBackground = true;
    splash.Shown += delegate { worker.Start(); };
    Application.Run(splash);
    if (error != null) MessageBox.Show(error, Title, MessageBoxButtons.OK, MessageBoxIcon.Error);
    return result;
   } catch (Exception ex) {
    MessageBox.Show("起動できませんでした。\n\n" + ex.Message, Title, MessageBoxButtons.OK, MessageBoxIcon.Error);
    return 1;
   }
   finally { if(acquired) mutex.ReleaseMutex(); }
  }
 }
}
