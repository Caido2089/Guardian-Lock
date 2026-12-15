using System;
using System.IO;
using System.Reflection;
using System.Windows.Forms;
using System.Drawing;

class Installer {
    static string folder = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                                        "Programs", "GuardianLock");
    static string target = Path.Combine(folder, "GuardianLock.exe");

    static void Shortcut(Environment.SpecialFolder location) {
        dynamic shell = Activator.CreateInstance(Type.GetTypeFromProgID("WScript.Shell"));
        dynamic link = shell.CreateShortcut(Path.Combine(Environment.GetFolderPath(location), "GuardianLock.lnk"));
        link.TargetPath = target;
        link.WorkingDirectory = folder;
        link.IconLocation = target + ",0";
        link.Save();
    }

    static void Install(bool desktop) {
        Directory.CreateDirectory(folder);
        string tmp = Path.Combine(folder, Path.GetRandomFileName());
        try {
            using (var input = Assembly.GetExecutingAssembly().GetManifestResourceStream("GuardianLock.exe"))
            using (var output = new FileStream(tmp, FileMode.CreateNew, FileAccess.Write)) {
                input.CopyTo(output);
            }
            if (File.Exists(target)) File.Replace(tmp, target, null);
            else File.Move(tmp, target);
        } finally {
            if (File.Exists(tmp)) File.Delete(tmp);
        }
        try {
            Shortcut(Environment.SpecialFolder.Programs);
            if (desktop) Shortcut(Environment.SpecialFolder.DesktopDirectory);
        } catch (Exception ex) {
            MessageBox.Show("Не удалось создать ярлык. Запускайте приложение из папки установки.\n" + ex.Message);
        }
    }

    [STAThread]
    static void Main() {
        Application.EnableVisualStyles();
        var form = new Form {
            Text = "Установка GuardianLock", ClientSize = new Size(540, 306),
            Icon = Icon.ExtractAssociatedIcon(Application.ExecutablePath),
            StartPosition = FormStartPosition.CenterScreen, FormBorderStyle = FormBorderStyle.FixedDialog,
            MaximizeBox = false, BackColor = Color.FromArgb(20,29,49), ForeColor = Color.White,
            Font = new Font("Segoe UI", 10), AutoScaleMode = AutoScaleMode.Dpi
        };
        form.Controls.Add(new Label {Left=24, Top=20, AutoSize=true, Text="GuardianLock   3.0",
            Font=new Font("Segoe UI", 19, FontStyle.Bold), ForeColor=Color.LightSkyBlue});
        form.Controls.Add(new Label {Left=26, Top=76, Width=490, Height=108,
            Text="Приложение будет доступно в меню «Пуск».\nПеред обновлением закройте GuardianLock.\n\n" + folder});
        var desktop = new CheckBox {Left=26, Top=187, Width=440, Text="Добавить ярлык на рабочий стол"};
        form.Controls.Add(desktop);
        var install = new Button {Left=342, Top=242, Width=172, Height=40, Text="Установить",
            BackColor=Color.LightSkyBlue, ForeColor=Color.MidnightBlue, FlatStyle=FlatStyle.Flat};
        var cancel = new Button {Left=209, Top=242, Width=120, Height=40, Text="Отмена", FlatStyle=FlatStyle.Flat};
        cancel.Click += delegate {form.Close();};
        install.Click += delegate {
            install.Enabled = false;
            try {
                Install(desktop.Checked);
                MessageBox.Show("GuardianLock установлен.\n" + target, "Готово");
                form.Close();
            } catch (Exception ex) {
                MessageBox.Show(ex.Message, "Ошибка установки");
                install.Enabled = true;
            }
        };
        form.Controls.Add(cancel);
        form.Controls.Add(install);
        form.CancelButton = cancel;
        Application.Run(form);
    }
}
