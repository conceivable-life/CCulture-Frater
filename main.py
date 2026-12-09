from Culture_UI import C_Culture_UI
import customtkinter

use_robot = True

if __name__ == "__main__":
    root = customtkinter.CTk()
    app = C_Culture_UI(root, use_robot)
    root.mainloop()

