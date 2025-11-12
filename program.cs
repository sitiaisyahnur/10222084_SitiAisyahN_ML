using System;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.RegularExpressions;
using Microsoft.ML;
using Microsoft.ML.Data;

namespace HoaxDetector
{
    // Model kelas data & output 
    public class BeritaData
    {
        [LoadColumn(0)] public string Label  { get; set; } = default!;
        [LoadColumn(1)] public string Berita { get; set; } = default!;
    }

    public class PredictionOut
    {
        [ColumnName("PredictedLabel")]
        public string PredictedLabel { get; set; } = default!;
        public float[] Score { get; set; } = default!;
    }

    // Program utama
    class Program
    {
        static void Main(string[] args)
        {
            var ml = new MLContext(seed: 42);

            // Clean CSV
            var raw   = "berita_HOAX_indonesia.csv";
            var clean = "berita_clean.csv";
            CleanCsv(raw, clean);
            Console.WriteLine($"✅ Data dibersihkan → {clean}");

            // Preview CSV bersih
            Console.WriteLine("\n📄 Preview 5 baris pertama (CSV bersih):");
            foreach (var l in File.ReadLines(clean).Take(6))
                Console.WriteLine(l);
            var totalLines = File.ReadLines(clean).Skip(1).Count();
            Console.WriteLine($"\n📊 Jumlah baris (tanpa header): {totalLines}");

            // Load data
            var data = ml.Data.LoadFromTextFile<BeritaData>(
                path: clean, hasHeader: true, separatorChar: ';');

            // Preview dari IDataView
            Console.WriteLine("\n🔎 Preview 3 baris (IDataView):");
            foreach (var r in ml.Data.CreateEnumerable<BeritaData>(data, false).Take(3))
                Console.WriteLine($"Label={r.Label} | Berita={(r.Berita.Length>80 ? r.Berita.Substring(0,80)+"..." : r.Berita)}");

            // Cek distribusi label
            Console.WriteLine("\n🔢 Distribusi label:");
            var dist = ml.Data.CreateEnumerable<BeritaData>(data, false)
                               .GroupBy(x => x.Label).Select(g => (g.Key, g.Count()));
            foreach (var d in dist) Console.WriteLine($"{d.Key}: {d.Item2}");

            // Split data
            Console.WriteLine("\nSplitting data...");
            var split = ml.Data.TrainTestSplit(data, testFraction: 0.2);
            Console.WriteLine("✅ Split selesai (80/20).");

            // Pipeline pembuatan model
            // FeaturizeText versi sederhana 
            var featurize = ml.Transforms.Text.FeaturizeText(
                outputColumnName: "Features",
                inputColumnName: "Berita");

            // Label string -> key, train, cache checkpoint
            var trainPipeline = ml.Transforms.Conversion.MapValueToKey(
                                    outputColumnName: "LabelKey",
                                    inputColumnName: "Label")
                .Append(featurize)
                .AppendCacheCheckpoint(ml)
                .Append(ml.MulticlassClassification.Trainers.SdcaMaximumEntropy(
                    labelColumnName: "LabelKey",
                    featureColumnName: "Features"
                ));

            // Training model
            Console.WriteLine("\n🚀 Training model...");
            var trained = trainPipeline.Fit(split.TrainSet);
            Console.WriteLine("✅ Training selesai.");

            // Evaluasi model 
            Console.WriteLine("\n📈 Evaluating...");
            var scored = trained.Transform(split.TestSet);
            var metrics = ml.MulticlassClassification.Evaluate(
                data: scored,
                labelColumnName: "LabelKey",
                scoreColumnName: "Score",
                predictedLabelColumnName: "PredictedLabel");

            Console.WriteLine($"\n--- Evaluation ---");
            Console.WriteLine($"MicroAccuracy   : {metrics.MicroAccuracy:P2}");
            Console.WriteLine($"MacroAccuracy   : {metrics.MacroAccuracy:P2}");
            Console.WriteLine($"LogLoss         : {metrics.LogLoss:F2}");
            Console.WriteLine($"LogLossReduction: {metrics.LogLossReduction:P2}");
            Console.WriteLine("------------------");

            // Serving : kembalikan PredictedLabel (key) -> string
            var servingPipeline = trainPipeline
                .Append(ml.Transforms.Conversion.MapKeyToValue(
                    outputColumnName: "PredictedLabel",
                    inputColumnName: "PredictedLabel"));

            var servingModel = servingPipeline.Fit(split.TrainSet);

            // Simpan model
            ml.Model.Save(servingModel, split.TrainSet.Schema, "hoaxmodel.zip");
            Console.WriteLine("\n💾 Model disimpan: hoaxmodel.zip");

            // Prediksi contoh
            var engine = ml.Model.CreatePredictionEngine<BeritaData, PredictionOut>(servingModel);
            var sample = new BeritaData
            {
                Berita = "Presiden umumkan kebijakan ekonomi baru untuk menstabilkan harga bahan pokok."
            };
            var pred = engine.Predict(sample);
            Console.WriteLine("\n🔮 Contoh Prediksi:");
            Console.WriteLine($"Teks   : {(sample.Berita.Length>100 ? sample.Berita.Substring(0,100)+"..." : sample.Berita)}");
            Console.WriteLine($"Label  : {pred.PredictedLabel}");
        }

        // Cleaner CSV aman
        static void CleanCsv(string srcPath, string dstPath)
        {
            using var sr = new StreamReader(srcPath, Encoding.UTF8, detectEncodingFromByteOrderMarks: true);
            using var sw = new StreamWriter(dstPath, false, new UTF8Encoding(encoderShouldEmitUTF8Identifier: false));

            sw.WriteLine("label;berita");

            string? line;
            string? current = null;
            bool haveStarted = false;

            bool IsStart(string s) =>
                s.StartsWith("valid;", StringComparison.OrdinalIgnoreCase) ||
                s.StartsWith("hoax;",  StringComparison.OrdinalIgnoreCase);

            string Sanitize(string s)
            {
                s = s.Replace('"', ' ').Replace('\t', ' ').Replace('\uFEFF', ' ');
                s = Regex.Replace(s, @"http\S+|www\.\S+", " ");
                s = s.Replace(';', ' ');
                s = Regex.Replace(s, @"\s+", " ").Trim();
                return s.ToLowerInvariant();
            }

            void FlushIfValid()
            {
                if (!string.IsNullOrWhiteSpace(current) && current!.Contains(';'))
                    sw.WriteLine(current);
                current = null;
            }

            while ((line = sr.ReadLine()) != null)
            {
                line = line.Trim();
                if (line.Length == 0) continue;

                if (IsStart(line))
                {
                    haveStarted = true;
                    FlushIfValid();

                    var parts  = line.Split(';', 2);
                    var label  = parts[0].Trim().ToLowerInvariant();
                    var berita = parts.Length > 1 ? Sanitize(parts[1]) : "";
                    current = $"{label};{berita}";
                }
                else
                {
                    if (!haveStarted) continue;
                    var cont = Sanitize(line);
                    if (!string.IsNullOrEmpty(cont))
                        current = current is null ? cont : $"{current} {cont}";
                }
            }

            FlushIfValid();
        }
    }
}
