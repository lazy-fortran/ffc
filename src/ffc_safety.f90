module ffc_safety
    !! Separate compilation of FortFront safety summaries. With --safety a
    !! compiled unit is checked against the summaries of the modules it uses,
    !! read from <module>.fsum on the include path like <module>.fmod, and
    !! the summary of every module it defines is written beside its .fmod.
    !! The summaries are the same text that fo caches; nothing here changes
    !! the generated code.
    use fortfront_safety, only: safety_check_source, safety_result_t, &
        safety_options_t, summary_set_t, summary_read, summary_write, &
        safety_code_name
    implicit none
    private

    public :: run_safety_check

contains

    subroutine run_safety_check(input_file, source, search_paths, output_file, &
            report, definite)
        !! report collects one line per finding; definite is true when one of
        !! them is certain.
        character(len=*), intent(in) :: input_file, source, output_file
        character(len=*), intent(in) :: search_paths(:)
        character(len=:), allocatable, intent(out) :: report
        logical, intent(out) :: definite
        type(safety_result_t) :: r
        type(safety_options_t) :: options
        character(len=:), allocatable :: imported, loaded
        character(len=16) :: buffer, code_text
        integer :: k

        report = ''
        definite = .false.
        loaded = ' '
        imported = ''
        call import_uses(source, search_paths, imported, loaded, 0)
        options%closed_world = .true.
        call safety_check_source(source, input_file, imported, r, options)
        if (.not. r%parsed) then
            report = input_file//': safety analysis skipped: '//r%error//new_line('a')
            return
        end if
        do k = 1, size(r%diagnostics)
            write (buffer, '(i0,":",i0)') r%diagnostics(k)%span%start%line, &
                r%diagnostics(k)%span%start%column
            write (code_text, '(i0)') r%diagnostics(k)%code
            if (mod(r%diagnostics(k)%code, 2) == 1) definite = .true.
            report = report//input_file//':'//trim(buffer)//': '// &
                trim(merge('error  ', 'warning', mod(r%diagnostics(k)%code, 2) == 1))// &
                ' ['//trim(code_text)//' '//safety_code_name(r%diagnostics(k)%code)// &
                '] '//r%diagnostics(k)%message//new_line('a')
        end do
        call write_module_summaries(r%summary, directory_of(output_file))
    end subroutine run_safety_check

    recursive subroutine import_uses(text, search_paths, imported, loaded, depth)
        !! Summaries of the modules named in USE statements of text, and of
        !! the modules those summaries use in turn.
        character(len=*), intent(in) :: text
        character(len=*), intent(in) :: search_paths(:)
        character(len=:), allocatable, intent(inout) :: imported, loaded
        integer, intent(in) :: depth
        character(len=:), allocatable :: line, name, summary
        integer :: start, finish

        if (depth > 32) return
        start = 1
        do while (start <= len(text))
            finish = index(text(start:), new_line('a'))
            if (finish == 0) then
                finish = len(text) + 1
            else
                finish = start + finish - 1
            end if
            line = lower(adjustl(text(start:finish - 1)))
            start = finish + 1
            name = used_module(line)
            if (len(name) == 0) cycle
            if (index(loaded, ' '//name//' ') > 0) cycle
            loaded = loaded//name//' '
            call read_summary(name, search_paths, summary)
            if (len(summary) == 0) cycle
            imported = imported//summary
            call import_uses(summary, search_paths, imported, loaded, depth + 1)
        end do
    end subroutine import_uses

    function used_module(line) result(name)
        !! Module of a `use` statement or of a summary `use` record.
        character(len=*), intent(in) :: line
        character(len=:), allocatable :: name
        character(len=:), allocatable :: rest
        integer :: k

        name = ''
        if (index(line, 'use ') /= 1 .and. index(line, 'use,') /= 1 .and. &
            index(line, 'use::') /= 1) return
        rest = adjustl(line(4:))
        if (index(rest, ',') == 1) then
            ! use, intrinsic :: or use, non_intrinsic ::
            if (index(rest, 'intrinsic') > 0 .and. index(rest, 'non_intrinsic') == 0) &
                return
            k = index(rest, '::')
            if (k == 0) return
            rest = adjustl(rest(k + 2:))
        else if (index(rest, '::') == 1) then
            rest = adjustl(rest(3:))
        end if
        k = scan(rest, ' ,!')
        if (k == 0) k = len(rest) + 1
        name = rest(1:k - 1)
    end function used_module

    subroutine read_summary(name, search_paths, text)
        character(len=*), intent(in) :: name
        character(len=*), intent(in) :: search_paths(:)
        character(len=:), allocatable, intent(out) :: text
        character(len=:), allocatable :: path
        logical :: exists
        integer :: k, unit, ios, bytes

        text = ''
        path = ''
        do k = 1, size(search_paths)
            if (len_trim(search_paths(k)) == 0) cycle
            inquire (file=trim(search_paths(k))//'/'//name//'.fsum', exist=exists)
            if (exists) then
                path = trim(search_paths(k))//'/'//name//'.fsum'
                exit
            end if
        end do
        if (len(path) == 0) then
            inquire (file=name//'.fsum', exist=exists)
            if (.not. exists) return
            path = name//'.fsum'
        end if
        open (newunit=unit, file=path, access='stream', form='unformatted', &
            status='old', action='read', iostat=ios)
        if (ios /= 0) return
        inquire (unit=unit, size=bytes)
        deallocate (text)
        allocate (character(len=max(bytes, 0)) :: text)
        if (bytes > 0) read (unit, iostat=ios) text
        close (unit)
        if (ios /= 0) text = ''
    end subroutine read_summary

    subroutine write_module_summaries(summary, directory)
        !! One <module>.fsum per module of the unit, each a complete summary.
        character(len=*), intent(in) :: summary, directory
        type(summary_set_t) :: set, one
        character(len=:), allocatable :: error, text
        integer :: k, unit, ios

        call summary_read(summary, set, error)
        if (len(error) > 0) return
        do k = 1, set%nmod
            if (index(set%mods(k)%name, '*') == 1) cycle
            one%nmod = 1
            if (allocated(one%mods)) deallocate (one%mods)
            allocate (one%mods(1))
            one%mods(1) = set%mods(k)
            call summary_write(one, text)
            open (newunit=unit, file=directory//set%mods(k)%name//'.fsum', &
                status='replace', access='stream', form='unformatted', &
                action='write', iostat=ios)
            if (ios /= 0) cycle
            write (unit, iostat=ios) text
            close (unit)
        end do
    end subroutine write_module_summaries

    function directory_of(path) result(directory)
        character(len=*), intent(in) :: path
        character(len=:), allocatable :: directory
        integer :: k

        k = index(path, '/', back=.true.)
        directory = path(1:k)
    end function directory_of

    pure function lower(text) result(out)
        character(len=*), intent(in) :: text
        character(len=len(text)) :: out
        integer :: i, c

        out = text
        do i = 1, len(text)
            c = iachar(text(i:i))
            if (c >= iachar('A') .and. c <= iachar('Z')) out(i:i) = achar(c + 32)
        end do
    end function lower

end module ffc_safety
