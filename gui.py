import random
import tkinter as tk
from tkinter import ttk, messagebox
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from model import CreditRiskModel
from experiments import run_series, mean_curve, mean_ci
import networkx as nx


class ModelGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Агент-ориентированная модель кредитного риска розничного портфеля")
        try:
            self.root.state('zoomed')            # Windows
        except tk.TclError:
            self.root.geometry("1300x800")       # macOS / Linux
        self.root.resizable(True, True)

        # Основные параметры
        self.n_borrowers_var = tk.IntVar(value=5000)
        self.n_steps_var = tk.IntVar(value=36)
        self.n_runs_var = tk.IntVar(value=200)
        self.share_guaranteed_var = tk.DoubleVar(value=0.3)
        self.max_guarantees_var = tk.IntVar(value=3)
        self.stress_prob_var = tk.DoubleVar(value=0.02)
        self.big_employer_share_var = tk.DoubleVar(value=0.0)
        self.forced_shock_month_var = tk.IntVar(value=-1)

        # Дополнительные параметры (открываются отдельным окном)
        # (имя в модели, подпись, значение по умолчанию, целое ли, минимум, максимум)
        self.advanced = [
            ("layoff_share", "Доля увольнений при стрессе работодателя", 0.15, False, 0, 1),
            ("guarantor_pay_prob", "Доля поручителей, готовых платить", 0.7, False, 0, 1),
            ("demand_delay", "Требование поручителю: после N мес. просрочки", 1, True, 1, 6),
            ("default_months", "Дефолт: N мес. непрерывной просрочки", 3, True, 1, 12),
            ("lgd", "Потеря банка при дефолте (доля долга)", 0.65, False, 0, 1),
            ("personal_shock_prob", "Неожиданный расход (вероятность в месяц)", 0.14, False, 0, 1),
            ("loan_amount_mean", "Средняя сумма кредита, BYN", 8700, False, 1000, 100000),
            ("cash_buffer_months", "Средний запас денег (месяцев дохода)", 0.8, False, 0, 6),
            ("find_job_prob", "Шанс найти работу в месяц", 0.2, False, 0, 1),
        ]
        self.adv_vars = {}
        for key, label, default, is_int, lo, hi in self.advanced:
            self.adv_vars[key] = tk.IntVar(value=default) if is_int else tk.DoubleVar(value=default)
        self.adv_window = None

        # Для сравнения экспериментов
        self.compare_param_var = tk.StringVar(value="Доля кредитов с поручителем")
        self.compare_values_var = tk.StringVar(value="0, 0.25, 0.5, 0.75")
        # название в окне -> (имя в модели, целое ли, минимум, максимум)
        self.compare_params = {
            "Доля кредитов с поручителем": ("share_guaranteed", False, 0, 1),
            "Лимит поручительств на человека": ("max_guarantees", True, 1, 1000),
            "Вероятность стресса работодателя": ("stress_prob", False, 0, 1),
            "Доля заёмщиков у крупного работодателя": ("big_employer_share", False, 0, 1),
        }
        for key, label, default, is_int, lo, hi in self.advanced:
            self.compare_params[label] = (key, is_int, lo, hi)

        self.status_var = tk.StringVar(value="Задайте параметры и запустите модель")

        # Хранилище для последней модели
        self.last_model = None
        self.last_finals = None
        self.last_seed = None
        self.fixed_pos = None

        self.create_widgets()

    # ------------------------------------------------------------------
    def create_widgets(self):
        # ЛЕВАЯ ЧАСТЬ: параметры
        params_frame = ttk.LabelFrame(self.root, text="Параметры модели", padding=10)
        params_frame.pack(side=tk.LEFT, fill=tk.Y, padx=10, pady=10)

        fields = [
            ("Количество заёмщиков:", self.n_borrowers_var),
            ("Количество месяцев:", self.n_steps_var),
            ("Число прогонов:", self.n_runs_var),
            ("Доля кредитов с поручителем:", self.share_guaranteed_var),
            ("Лимит поручительств на человека:", self.max_guarantees_var),
            ("Вероятность стресса работодателя:", self.stress_prob_var),
            ("Доля заёмщиков у крупного работодателя:", self.big_employer_share_var),
            ("Месяц шока крупного работодателя (-1 нет):", self.forced_shock_month_var),
        ]
        row = 0
        for text, var in fields:
            ttk.Label(params_frame, text=text).grid(row=row, column=0, sticky=tk.W, pady=4)
            ttk.Entry(params_frame, textvariable=var, width=10).grid(row=row, column=1, padx=10, pady=4)
            row += 1

        self.adv_button = ttk.Button(params_frame, text="Дополнительные параметры...",
                                     command=self.open_advanced, width=34)
        self.adv_button.grid(row=row, column=0, columnspan=2, pady=(10, 4))
        row += 1
        ttk.Button(params_frame, text="ЗАПУСТИТЬ МОДЕЛЬ", command=self.run_model, width=34).grid(
            row=row, column=0, columnspan=2, pady=4)

        row += 1
        ttk.Separator(params_frame, orient='horizontal').grid(row=row, column=0, columnspan=2, sticky="ew", pady=10)

        # Блок для сравнения экспериментов
        row += 1
        ttk.Label(params_frame, text="СРАВНЕНИЕ ЭКСПЕРИМЕНТОВ", font=("Arial", 10, "bold")).grid(
            row=row, column=0, columnspan=2, pady=(0, 6))
        row += 1
        ttk.Label(params_frame, text="Параметр для сравнения:").grid(row=row, column=0, columnspan=2, sticky=tk.W)
        row += 1
        combo = ttk.Combobox(params_frame, textvariable=self.compare_param_var, width=40, state="readonly")
        combo['values'] = tuple(self.compare_params.keys())
        combo.grid(row=row, column=0, columnspan=2, pady=4)
        row += 1
        ttk.Label(params_frame, text="Значения (через запятую):").grid(row=row, column=0, sticky=tk.W, pady=4)
        ttk.Entry(params_frame, textvariable=self.compare_values_var, width=16).grid(row=row, column=1, padx=10)
        row += 1
        ttk.Button(params_frame, text="СРАВНИТЬ", command=self.compare_experiments, width=34).grid(
            row=row, column=0, columnspan=2, pady=(8, 4))
        row += 1
        ttk.Button(params_frame, text="СОХРАНИТЬ РЕЗУЛЬТАТЫ", command=self.save_results, width=34).grid(
            row=row, column=0, columnspan=2, pady=4)
        row += 1
        ttk.Label(params_frame, textvariable=self.status_var, wraplength=300, foreground="gray").grid(
            row=row, column=0, columnspan=2, pady=(10, 0))

        # ПРАВАЯ ЧАСТЬ: вкладки
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(0, 10), pady=10)

        tab_dyn = ttk.Frame(self.notebook)
        self.notebook.add(tab_dyn, text="Динамика")
        self.figure = plt.Figure(figsize=(7, 4.5), dpi=100)
        self.ax = self.figure.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.figure, master=tab_dyn)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        tab_graph = ttk.Frame(self.notebook)
        self.notebook.add(tab_graph, text="Граф поручительства")
        self.figure_graph = plt.Figure(figsize=(7, 5), dpi=100)
        self.ax_graph = self.figure_graph.add_subplot(111)
        self.canvas_graph = FigureCanvasTkAgg(self.figure_graph, master=tab_graph)
        self.canvas_graph.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        tab_text = ttk.Frame(self.notebook)
        self.notebook.add(tab_text, text="Результаты")
        self.text_output = tk.Text(tab_text, height=10, width=70, font=("Consolas", 10), padx=8, pady=8)
        self.text_output.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        self.ax.text(0.5, 0.5, "Запустите модель", ha="center", va="center",
                     color="gray", transform=self.ax.transAxes)
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        self.canvas.draw()

    # ------------------------------------------------------------------
    # Дополнительные параметры
    # ------------------------------------------------------------------
    def open_advanced(self):
        if self.adv_window is not None:
            self.adv_window.deiconify()
            self.adv_window.lift()
            return
        win = tk.Toplevel(self.root)
        win.title("Дополнительные параметры")
        win.resizable(False, False)
        win.protocol("WM_DELETE_WINDOW", self.close_advanced)
        self.adv_window = win

        frame = ttk.LabelFrame(win, text="Второстепенные допущения модели", padding=10)
        frame.pack(padx=10, pady=10)
        for row, (key, label, default, is_int, lo, hi) in enumerate(self.advanced):
            ttk.Label(frame, text=label).grid(row=row, column=0, sticky=tk.W, pady=4)
            ttk.Entry(frame, textvariable=self.adv_vars[key], width=10).grid(row=row, column=1, padx=10, pady=4)
            ttk.Label(frame, text=f"по умолчанию {default}", foreground="gray").grid(row=row, column=2, sticky=tk.W)

        buttons = ttk.Frame(win)
        buttons.pack(pady=(0, 10))
        ttk.Button(buttons, text="Сбросить", command=self.reset_advanced).pack(side=tk.LEFT, padx=5)
        ttk.Button(buttons, text="Закрыть", command=self.close_advanced).pack(side=tk.LEFT, padx=5)

    def close_advanced(self):
        self.update_adv_button()
        if self.adv_window is not None:
            self.adv_window.withdraw()

    def reset_advanced(self):
        for key, label, default, is_int, lo, hi in self.advanced:
            self.adv_vars[key].set(default)
        self.update_adv_button()

    def changed_advanced(self):
        changed = []
        for key, label, default, is_int, lo, hi in self.advanced:
            try:
                value = self.adv_vars[key].get()
            except Exception:
                continue
            if abs(value - default) > 1e-12:
                changed.append((label, value))
        return changed

    def update_adv_button(self):
        n = len(self.changed_advanced())
        self.adv_button.config(text="Дополнительные параметры..." + (f" (изменено: {n})" if n else ""))

    # ------------------------------------------------------------------
    # Параметры и проверка
    # ------------------------------------------------------------------
    def get_params(self):
        # Считывает параметры из полей ввода
        return {
            "n_borrowers": self.n_borrowers_var.get(),
            "n_steps": self.n_steps_var.get(),
            "n_runs": self.n_runs_var.get(),
            "share_guaranteed": self.share_guaranteed_var.get(),
            "max_guarantees": self.max_guarantees_var.get(),
            "stress_prob": self.stress_prob_var.get(),
            "big_employer_share": self.big_employer_share_var.get(),
            "forced_shock_month": self.forced_shock_month_var.get(),
            **{key: var.get() for key, var in self.adv_vars.items()},
        }

    def validate_inputs(self, p):
        # Проверка корректности входных параметров
        if p["n_borrowers"] < 10:
            messagebox.showerror("Ошибка", "Количество заёмщиков должно быть не менее 10")
            return False
        if p["n_borrowers"] > 10000:
            messagebox.showwarning("Предупреждение",
                "Слишком много заёмщиков. Работа может быть медленной. Рекомендуется до 5000.")
        for name, label in [("share_guaranteed", "Доля кредитов с поручителем"),
                            ("big_employer_share", "Доля заёмщиков у крупного работодателя"),
                            ("stress_prob", "Вероятность стресса")]:
            if p[name] < 0 or p[name] > 1:
                messagebox.showerror("Ошибка", f"{label} должна быть в диапазоне [0, 1]")
                return False
        if p["max_guarantees"] < 1:
            messagebox.showerror("Ошибка", "Лимит поручительств должен быть не менее 1")
            return False
        if p["n_steps"] < 1:
            messagebox.showerror("Ошибка", "Количество месяцев должно быть не менее 1")
            return False
        if p["forced_shock_month"] >= p["n_steps"]:
            messagebox.showerror("Ошибка", "Месяц шока должен быть меньше числа месяцев (или -1, если шока нет)")
            return False
        if p["n_runs"] < 1:
            messagebox.showerror("Ошибка", "Число прогонов должно быть не менее 1")
            return False
        for key, label, default, is_int, lo, hi in self.advanced:
            if not lo <= p[key] <= hi:
                messagebox.showerror("Ошибка", f"«{label}» должен быть в диапазоне [{lo}; {hi}] "
                                               f"(Дополнительные параметры)")
                return False
        if p["n_runs"] * p["n_borrowers"] * p["n_steps"] > 50_000_000:
            messagebox.showwarning("Предупреждение",
                "Такой запуск может занять много времени. Уменьшите число прогонов или заёмщиков.")
        return True

    # ------------------------------------------------------------------
    # Запуск модели
    # ------------------------------------------------------------------
    def run_model(self):
        try:
            p = self.get_params()
        except Exception as e:
            messagebox.showerror("Ошибка", f"Неверные параметры: {e}")
            return
        if not self.validate_inputs(p):
            return
        self.update_adv_button()

        seed = random.randrange(1, 10 ** 9)      # каждый запуск — новая случайная реализация
        self.last_seed = seed
        n_steps, n_runs = p.pop("n_steps"), p.pop("n_runs")
        self.status_var.set(f"Запуск: {n_runs} прогонов, {p['n_borrowers']} заёмщиков...")
        self.root.update()

        # Серия прогонов
        monthly, finals = run_series(n_runs, n_steps, base_seed=seed, **p)
        self.last_finals = finals

        # Последний прогон нужен для графа и причин дефолтов
        self.last_model = CreditRiskModel(seed=seed, **p)
        self.last_model.run_model(n_steps)

        d_mean, d_lo, d_hi = mean_ci(list(finals["Default_Share"] * 100))
        l_mean, l_lo, l_hi = mean_ci(list(finals["Loss_Rate"] * 100))

        # Текст результатов
        self.text_output.delete(1.0, tk.END)
        self.text_output.insert(tk.END, "РЕЗУЛЬТАТЫ МОДЕЛИРОВАНИЯ\n")
        self.text_output.insert(tk.END, "=" * 50 + "\n")
        self.text_output.insert(tk.END, f"Заёмщиков: {p['n_borrowers']}, месяцев: {n_steps}, прогонов: {n_runs}\n")
        changed = self.changed_advanced()
        if changed:
            self.text_output.insert(tk.END, "Изменены доп. параметры: "
                                    + "; ".join(f"{name} = {value}" for name, value in changed) + "\n")
        self.text_output.insert(tk.END, "\n")
        self.text_output.insert(tk.END, f"ДОЛЯ ДЕФОЛТОВ: {d_mean:.2f}%  (95% ДИ: {d_lo:.2f}–{d_hi:.2f})\n")
        self.text_output.insert(tk.END, f"ПОТЕРИ БАНКА: {l_mean:.2f}% от портфеля  (95% ДИ: {l_lo:.2f}–{l_hi:.2f})\n")
        self.text_output.insert(tk.END, f"Потери в худших 5% прогонов: {finals['Loss_Rate'].quantile(0.95) * 100:.2f}%\n")
        self.text_output.insert(tk.END, f"Выплаты поручителей (в среднем): {finals['Guarantor_Payments'].mean():,.0f}\n\n")
        self.text_output.insert(tk.END, "Причины дефолтов (последний прогон):\n")
        data = self.last_model.get_agents_dataframe()
        causes = data[data["status"] == 2]["default_cause"].value_counts()
        if causes.empty:
            self.text_output.insert(tk.END, "  дефолтов нет\n")
        for name, count in causes.items():
            self.text_output.insert(tk.END, f"  {name}: {count}\n")

        # График динамики: среднее по прогонам и интервал 5–95%
        self.ax.clear()
        for column, label, color in [("Overdue_Share", "Просрочка", "orange"),
                                     ("Default_Share", "Дефолт", "red")]:
            mean, lo, hi = mean_curve(monthly, column)
            self.ax.plot(mean.index, mean * 100, color=color, linewidth=2, label=label)
            self.ax.fill_between(mean.index, lo * 100, hi * 100, color=color, alpha=0.15)
        self.ax.set_xlabel("Месяц")
        self.ax.set_ylabel("Доля заёмщиков, %")
        self.ax.set_title("Динамика просрочки и дефолтов (среднее по прогонам, полоса 5–95%)")
        self.ax.grid(True, linestyle="--", alpha=0.7)
        self.ax.legend(loc="upper left")
        self.figure.tight_layout()
        self.canvas.draw()

        # Граф
        self.fixed_pos = None
        self.draw_final_network()
        self.status_var.set(f"Готово: дефолты {d_mean:.2f}%, потери {l_mean:.2f}%")

    def draw_final_network(self):
        if not self.last_model:
            return

        self.ax_graph.clear()
        full = self.last_model.graph
        agents = self.last_model.agents_dict

        # Рисуем только участников поручительства (иначе граф нечитаем). Всегда показываем заёмщиков
        # с просрочкой и дефолтом и их поручителей, чтобы было видно, как проблемы идут по связям;
        # если места осталось, добавляем самые связные узлы («звёзды»).
        in_network = [n for n in full.nodes() if full.degree(n) > 0]
        problem = [n for n in in_network if agents[n].status >= 1]
        shown = set(problem)
        for n in problem:
            shown.update(full.predecessors(n))
        rest = sorted((n for n in in_network if n not in shown), key=lambda n: full.degree(n), reverse=True)
        shown.update(rest[:max(0, 300 - len(shown))])
        nodes = list(shown)
        graph = full.subgraph(nodes)

        if len(nodes) == 0:
            self.ax_graph.text(0.5, 0.5, "Поручительств нет", ha="center", va="center",
                               color="gray", transform=self.ax_graph.transAxes)
            self.ax_graph.axis("off")
            self.canvas_graph.draw()
            return

        colors = {0: 'lightgreen', 1: 'orange', 2: 'red'}
        node_colors = [colors[agents[n].status] for n in graph.nodes()]
        node_sizes = [40 + 80 * agents[n].guarantees_given for n in graph.nodes()]

        # Фиксируем расположение узлов
        if self.fixed_pos is None:
            self.fixed_pos = nx.spring_layout(graph, seed=42, k=0.6)

        nx.draw(graph, self.fixed_pos, ax=self.ax_graph, node_color=node_colors, node_size=node_sizes,
                with_labels=False, edge_color='gray', alpha=0.7, linewidths=1.0, arrows=True, arrowsize=6)

        states = [a.status for a in agents.values()]
        shown_states = [agents[n].status for n in graph.nodes()]
        self.ax_graph.set_title(
            f"Финальное состояние | В портфеле ({len(states)} заёмщиков): просрочка {states.count(1)}, "
            f"дефолт {states.count(2)}\n"
            f"Показано {len(nodes)} из {len(in_network)} участников поручительства "
            f"(просрочка {shown_states.count(1)}, дефолт {shown_states.count(2)}; "
            "все проблемные и их поручители + самые связные)\n"
            "стрелка: поручитель → заёмщик; зелёные платят, оранжевые в просрочке, красные в дефолте; "
            "большие узлы — «звёзды»", fontsize=9)
        self.canvas_graph.draw()

    # ------------------------------------------------------------------
    # Сравнение экспериментов
    # ------------------------------------------------------------------
    def compare_experiments(self):
        try:
            p = self.get_params()
            compare_param_ru = self.compare_param_var.get()
            compare_values = [int(x.strip()) if '.' not in x else float(x.strip())
                              for x in self.compare_values_var.get().split(',')]
        except Exception as e:
            messagebox.showerror("Ошибка", f"Неверные параметры для сравнения: {e}")
            return
        if compare_param_ru not in self.compare_params:
            messagebox.showerror("Ошибка", f"Неизвестный параметр: {compare_param_ru}")
            return
        param_name, is_int, low, high = self.compare_params[compare_param_ru]
        if not self.validate_inputs(p):
            return
        self.update_adv_button()

        valid, skipped = [], []
        for val in compare_values:
            if is_int:
                val = int(val)
            (valid if low <= val <= high else skipped).append(val)
        if not valid:
            messagebox.showerror("Ошибка", "Нет корректных значений для сравнения")
            return

        # Один seed на все значения: разница между сценариями не теряется в случайном шуме
        seed = random.randrange(1, 10 ** 9)
        self.last_seed = seed
        n_steps, n_runs = p.pop("n_steps"), p.pop("n_runs")

        self.text_output.delete(1.0, tk.END)
        self.text_output.insert(tk.END, "СРАВНЕНИЕ ЭКСПЕРИМЕНТОВ\n" + "=" * 50 + "\n")
        self.text_output.insert(tk.END, f"Параметр: {compare_param_ru}\nПрогонов на значение: {n_runs}\n\n")
        if skipped:
            self.text_output.insert(tk.END, f"Пропущены значения вне допустимого диапазона: {skipped}\n\n")

        self.ax.clear()
        results = {}
        model_params = None
        for i, val in enumerate(valid):
            self.status_var.set(f"Сравнение: {compare_param_ru} = {val} ({i + 1} из {len(valid)})...")
            self.root.update()
            model_params = dict(p)
            model_params[param_name] = val
            monthly, finals = run_series(n_runs, n_steps, base_seed=seed, **model_params)

            d_mean, d_lo, d_hi = mean_ci(list(finals["Default_Share"] * 100))
            l_mean, _, _ = mean_ci(list(finals["Loss_Rate"] * 100))
            results[val] = (d_mean, d_lo, d_hi, l_mean)

            mean, lo, hi = mean_curve(monthly, "Default_Share")
            self.ax.plot(mean.index, mean * 100, linewidth=2, label=f"{val}")
            self.ax.fill_between(mean.index, lo * 100, hi * 100, alpha=0.12)

        self.ax.set_xlabel("Месяц")
        self.ax.set_ylabel("Доля дефолтов, %")
        self.ax.set_title(f"Сравнение: {compare_param_ru}")
        self.ax.grid(True, linestyle="--", alpha=0.7)
        self.ax.legend(loc="upper left", title="значение")
        self.figure.tight_layout()
        self.canvas.draw()

        # Итоговая таблица
        self.text_output.insert(tk.END, "ИТОГОВАЯ ТАБЛИЦА (среднее по прогонам):\n")
        self.text_output.insert(tk.END, f"{'значение':>10} {'дефолты, %':>12} {'95% ДИ':>16} {'потери, %':>11}\n")
        for val, (d, lo, hi, loss) in results.items():
            self.text_output.insert(tk.END, f"{val:>10} {d:>12.2f} {'[%.2f; %.2f]' % (lo, hi):>16} {loss:>11.2f}\n")

        # Модель для графа
        self.last_model = CreditRiskModel(seed=seed, **model_params)
        self.last_model.run_model(n_steps)
        self.fixed_pos = None
        self.draw_final_network()
        self.status_var.set(f"Сравнение завершено ({len(valid)} значений)")

    # ------------------------------------------------------------------
    def save_results(self):
        if not self.last_model:
            messagebox.showwarning("Предупреждение", "Сначала запустите модель")
            return

        from datetime import datetime
        filename = f"results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        m = self.last_model

        with open(filename, 'w', encoding='utf-8') as f:
            f.write("Результаты моделирования кредитного риска розничного портфеля\n")
            f.write("=" * 60 + "\n\n")
            f.write("Параметры модели:\n")
            f.write(f"  Заёмщиков: {m.n_borrowers}\n")
            f.write(f"  Месяцев: {len(m.datacollector.get_model_vars_dataframe()) - 1}\n")
            f.write(f"  Доля кредитов с поручителем: {m.share_guaranteed}\n")
            f.write(f"  Лимит поручительств: {m.max_guarantees}\n")
            f.write(f"  Вероятность стресса работодателя: {m.stress_prob}\n")
            f.write(f"  Доля заёмщиков у крупного работодателя: {m.big_employer_share}\n")
            f.write(f"  Месяц шока: {m.forced_shock_month}\n")
            for key, label, default, is_int, lo, hi in self.advanced:
                f.write(f"  {label}: {getattr(m, key)}\n")
            f.write(f"  Seed: {self.last_seed}\n\n")
            f.write("Результаты последнего прогона:\n")
            f.write(f"  Доля дефолтов: {m.get_default_share():.2%}\n")
            f.write(f"  Потери банка: {m.get_loss_rate():.2%} от портфеля\n")
            f.write(f"  Выплаты поручителей: {m.get_guarantor_payments():,.0f}\n")
            if self.last_finals is not None:
                f.write(f"\nСерия из {len(self.last_finals)} прогонов:\n")
                f.write(f"  Средняя доля дефолтов: {self.last_finals['Default_Share'].mean():.2%}\n")
                f.write(f"  Средние потери: {self.last_finals['Loss_Rate'].mean():.2%}\n")

        self.status_var.set(f"Сохранено: {filename}")
        messagebox.showinfo("Сохранено", f"Результаты сохранены в файл:\n{filename}")


# Запуск приложения
if __name__ == "__main__":
    root = tk.Tk()
    app = ModelGUI(root)
    root.mainloop()
