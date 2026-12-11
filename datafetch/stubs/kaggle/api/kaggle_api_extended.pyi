class KaggleApi:
    def authenticate(self) -> None: ...
    def dataset_download_files(
        self,
        dataset: str,
        path: str | None = None,
        force: bool = False,
        quiet: bool = True,
        unzip: bool = False,
        licenses: list[str] = ...,
    ) -> None: ...