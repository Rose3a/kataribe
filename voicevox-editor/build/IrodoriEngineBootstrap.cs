using System;
using System.IO;
using System.Diagnostics;
using System.Text.RegularExpressions;
class EngineBootstrap {
 static int Main(string[] args) {
  try {
   string home = AppDomain.CurrentDomain.BaseDirectory;
   string root = Path.GetFullPath(Path.Combine(home,File.ReadAllText(Path.Combine(home,"irodori-engine-path.txt")).Trim()));
   string box = Directory.GetParent(root).FullName;
   string python = Path.Combine(box,".local","venv","Scripts","python.exe");
   foreach(string arg in args) if (arg.Contains("\"") || arg.Contains("\n")) return 2;
   // The editor settings write .local\engine-backend.json ({"backend":"python"|"rust"}).
   // A missing file or any other value means Python (stable).
   if (ReadBackend(box) == "rust") {
    string rsExe = Environment.GetEnvironmentVariable("KATARIBE_RS_EXE");
    if (string.IsNullOrEmpty(rsExe)) rsExe = Path.Combine(box,".local","rust-engine","kataribe-rs.exe");
    string rsPlans = Environment.GetEnvironmentVariable("KATARIBE_RS_PLANS");
    if (string.IsNullOrEmpty(rsPlans)) rsPlans = Path.Combine(box,".local","rust-engine","plans");
    if (File.Exists(rsExe) && Directory.Exists(rsPlans))
     return Run(box, rsExe, "serve \"" + rsPlans + "\" " + PortOf(args), Path.GetDirectoryName(rsExe), true);
    Console.Error.WriteLine("[engine] Rust engine selected but not found (exe: " + rsExe + ", plans: " + rsPlans + "). Starting the Python engine instead.");
   }
   if (!File.Exists(python) || !File.Exists(Path.Combine(box,".local","setup.json"))) {
    Console.Error.WriteLine("Run kataribe.exe at the ZIP root to complete first setup."); return 2;
   }
   string command = "\"" + Path.Combine(root,"wrapper","editor_engine.py") + "\"";
   if(args.Length > 0) command += " \"" + string.Join("\" \"", args) + "\"";
   return Run(box, python, "-u " + command, root, false);
  } catch(Exception ex) { Console.Error.WriteLine(ex); return 1; }
 }
 static string ReadBackend(string box) {
  try {
   string text = File.ReadAllText(Path.Combine(box,".local","engine-backend.json"));
   Match m = Regex.Match(text, "\"backend\"[ \t\r\n]*:[ \t\r\n]*\"([a-z]+)\"");
   if (m.Success && m.Groups[1].Value == "rust") return "rust";
  } catch(Exception) {}
  return "python";
 }
 // The editor passes "--port N" (it can differ from 50125 when that port is busy).
 static string PortOf(string[] args) {
  for (int i = 0; i + 1 < args.Length; i++)
   if (args[i] == "--port" && Regex.IsMatch(args[i+1], "^[0-9]+$")) return args[i+1];
  return "50125";
 }
 static int Run(string box, string exe, string arguments, string workDir, bool rust) {
  var start = new ProcessStartInfo(exe, arguments);
  start.WorkingDirectory=workDir; start.UseShellExecute=false; start.CreateNoWindow=true;
  if (rust) {
   start.EnvironmentVariables["KATARIBE_HOME"]=box;
   start.EnvironmentVariables["KATARIBE_SETTINGS"]=Path.Combine(box,".local","rust-engine","rust-settings.json");
   start.EnvironmentVariables["KATARIBE_SPEAKER_SAVE_DIR"]=Path.Combine(box,"speakers");
  } else {
   start.EnvironmentVariables["PYTHONIOENCODING"]="utf-8";
   start.EnvironmentVariables["PYTHONUTF8"]="1";
  }
  start.EnvironmentVariables["IRODORI_RUNTIME_DIR"]=Path.Combine(box,"runtime");
  start.EnvironmentVariables["IRODORI_HF_HOME"]=Path.Combine(box,".cache","huggingface");
  start.EnvironmentVariables["HF_HOME"]=Path.Combine(box,".cache","huggingface");
  start.EnvironmentVariables["IRODORI_CACHE_DIR"]=Path.Combine(box,".cache","irodori-tts-cache");
  start.EnvironmentVariables["IRODORI_MODEL_DIR"]=Path.Combine(box,"models");
  start.EnvironmentVariables["IRODORI_EMBED_DIR"]=Path.Combine(box,"speakers");
  start.EnvironmentVariables["IRODORI_OUT_DIR"]=Path.Combine(box,"outputs");
  Directory.CreateDirectory(Path.Combine(box,"logs"));
  start.RedirectStandardOutput=true; start.RedirectStandardError=true;
  using(var log = new StreamWriter(Path.Combine(box,"logs","engine-" + Process.GetCurrentProcess().Id + ".log"),true)) {
   log.AutoFlush=true;
   using(var process = new Process()) {
    process.StartInfo=start;
    process.OutputDataReceived += (s,e) => { if(e.Data!=null) { lock(log) log.WriteLine(e.Data); Console.WriteLine(e.Data); } };
    process.ErrorDataReceived += (s,e) => { if(e.Data!=null) { lock(log) log.WriteLine(e.Data); Console.Error.WriteLine(e.Data); } };
    process.Start(); process.BeginOutputReadLine(); process.BeginErrorReadLine();
    process.WaitForExit(); return process.ExitCode;
   }
  }
 }
}
