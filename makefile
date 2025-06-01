dev-commit:
	@echo "Committing changes to the development branch"
	@git add . && git commit -m "$(message)" && git push origin dev